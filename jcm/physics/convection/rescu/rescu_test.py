"""Tests for the ResCu port: network parity, saturation, fixers, term."""

import os

import jax.numpy as jnp
import numpy as np
import pytest

from jcm.physics.convection.rescu import fixers
from jcm.physics.convection.rescu.cam_saturation import vqsatd2
from jcm.physics.convection.rescu.effective_radius import m2005_effradius
from jcm.physics.convection.rescu.network import (
    load_npz_params, n_res_blocks, resnet1d_apply,
)

_PORT = "/pscratch/sd/h/hanyilun/jcm_rescu/rescu_port"
_HAVE_WEIGHTS = os.path.exists(f"{_PORT}/fixtures/parity_fixtures.npz")


@pytest.mark.skipif(not _HAVE_WEIGHTS, reason="exported weights not on this host")
@pytest.mark.parametrize("tag,wfile", [
    ("super", "rescu_super_epoch099.npz"),
    ("cloud", "nn_cloud.npz"),
])
def test_network_parity_vs_pytorch(tag, wfile):
    """The JAX forward must match the exported PyTorch outputs (f32 noise)."""
    fx = np.load(f"{_PORT}/fixtures/parity_fixtures.npz")
    params = load_npz_params(f"{_PORT}/weights/{wfile}")
    y = np.asarray(resnet1d_apply(params, fx[f"x_{tag}"], n_res_blocks(params)))
    assert np.abs(y - fx[f"y_{tag}"]).max() < 5e-5


def test_vqsatd2_values_and_derivative():
    t = jnp.array([220.0, 260.0, 280.0, 300.0])
    p = jnp.array([30000.0, 60000.0, 85000.0, 100000.0])
    _, qs, dqsdt = vqsatd2(t, p)
    # Rough physical anchors: ~2.2e-2 kg/kg at 300 K / 1000 hPa.
    assert 1.5e-2 < float(qs[3]) < 3.0e-2
    assert float(qs[0]) < 1e-4
    # Derivative consistent with a finite difference of qs itself.
    eps = 0.05
    _, qs_p, _ = vqsatd2(t + eps, p)
    _, qs_m, _ = vqsatd2(t - eps, p)
    fd = (qs_p - qs_m) / (2 * eps)
    assert np.allclose(np.asarray(dqsdt), np.asarray(fd), rtol=0.08)


def test_correct_rh_only_acts_on_supersaturation():
    nlev, ncols = 30, 3
    p = jnp.linspace(2000.0, 100000.0, nlev)[:, None] * jnp.ones((1, ncols))
    t = jnp.linspace(210.0, 295.0, nlev)[:, None] * jnp.ones((1, ncols))
    _, qs, _ = vqsatd2(t, p)
    qv = qs * jnp.array([0.5, 1.0, 1.2])[None, :]   # sub-sat, sat, super-sat
    d_t, dqv = fixers.correct_rh(p, t, qv, 1800.0)
    assert float(jnp.abs(dqv[:, 0]).max()) == 0.0
    assert float(jnp.abs(dqv[:, 1]).max()) == 0.0
    assert float(dqv[:, 2].min()) < 0.0             # removes water
    assert float(d_t[:, 2].max()) > 0.0             # latent heating
    # Relaxation over tau=86400 with dt=1800: RH decreases by ~dt/tau.
    rh_before = qv[:, 2] / qs[:, 2]
    _, qs2, _ = vqsatd2(t[:, 2] + d_t[:, 2], p[:, 2])
    rh_after = (qv[:, 2] + dqv[:, 2]) / qs2
    assert float((rh_before - rh_after).min()) > 0.0
    assert float((rh_before - rh_after).max()) < 0.01


def test_tendency_limits_shapes_and_edges():
    nlev, ncols = 30, 2
    t = jnp.linspace(210.0, 300.0, nlev)[:, None] * jnp.ones((1, ncols))
    phi = jnp.linspace(30000.0, 0.0, nlev)[:, None] * 9.8 * jnp.ones((1, ncols))
    qv = jnp.linspace(1e-6, 1.5e-2, nlev)[:, None] * jnp.ones((1, ncols))
    dtlim = fixers.dse_tendency_limit(t, phi, 1800.0)
    dqlim = fixers.q_tendency_limit(qv, 1800.0)
    for lim in (dtlim, dqlim):
        assert lim.shape == (nlev, ncols)
        assert float(jnp.abs(lim[0]).max()) == 0.0    # top edge zero
        assert float(jnp.abs(lim[-1]).max()) == 0.0   # bottom edge zero
        assert bool(jnp.all(jnp.isfinite(lim)))
    # A stably-stratified column has decreasing-with-height s => the
    # limit magnitude is positive in the interior.
    assert float(jnp.abs(dtlim[1:-1]).max()) > 0.0


def test_m2005_defaults_and_ranges():
    # No condensate -> deployed defaults (10 um liquid, 25 um ice, 500 um snow).
    effl, effi, res, des = m2005_effradius(
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 85000.0, 280.0)
    assert (float(effl), float(effi), float(res)) == (10.0, 25.0, 500.0)
    # A realistic cloud: radii inside the clamp ranges.
    effl, effi, res, _ = m2005_effradius(
        2e-4, 5e7, 1e-5, 1e5, 1e-5, 1e3, 0.3, 70000.0, 260.0)
    assert 1.0 < float(effl) < 25.0
    assert 5.0 < float(effi) < 200.0
    assert 15.0 <= float(res) <= 3000.0


@pytest.mark.skipif(not _HAVE_WEIGHTS, reason="exported weights not on this host")
def test_term_seeding_then_activation():
    """The term contributes nothing for seed_steps calls, then fires."""
    from jcm.forcing import ForcingData
    from jcm.physics.clouds.cloud_data import CloudData
    from jcm.physics.convection.rescu.term import ResCuConvection
    from jcm.physics.convection.rescu.types import ResCuData
    from jcm.physics_interface import PhysicsState
    from jcm.terrain import TerrainData
    from jcm.utils import get_coords

    term = ResCuConvection(
        super_weights=f"{_PORT}/weights/rescu_super_epoch099.npz",
        cloud_weights=f"{_PORT}/weights/nn_cloud.npz",
        norms=f"{_PORT}/weights/rescu_norms.npz",
    )
    nlev = 30
    coords = get_coords(
        np.linspace(0.0, 1.0, nlev + 1), spectral_truncation=21,
    )
    term.cache_coords(coords)
    nodal = coords.horizontal.nodal_shape
    ncols = nodal[0] * nodal[1]

    lev = jnp.linspace(0.0, 1.0, nlev)[:, None]
    shape = (nlev, ncols)
    state = PhysicsState(
        u_wind=jnp.zeros(shape), v_wind=jnp.zeros(shape),
        temperature=jnp.broadcast_to(200.0 + 95.0 * lev ** 1.2, shape),
        # kg/kg NUMERIC (the physics-side convention despite g/kg attrs)
        specific_humidity=jnp.broadcast_to(0.016 * lev ** 3, shape),
        geopotential=jnp.broadcast_to(9.8 * 32000.0 * (1 - lev) ** 1.5, shape),
        normalized_surface_pressure=jnp.ones((ncols,)),
        tracers={"qc": jnp.zeros(shape), "qi": jnp.zeros(shape)},
    )
    p_half = jnp.broadcast_to(
        jnp.linspace(100.0, 1.0e5, nlev + 1)[:, None], (nlev + 1, ncols))
    diagnostics = {
        "_dt_seconds": 1800.0,
        "pressure_full": (p_half[1:] + p_half[:-1]) / 2,
        "pressure_half": p_half,
        "clouds": CloudData.zeros((ncols,), nlev),
        "rescu": ResCuData.zeros((ncols,), nlev),
    }
    forcing = ForcingData.zeros(nodal)
    terrain = TerrainData.aquaplanet(coords)

    for step in range(3):
        tend, diagnostics = term(state, diagnostics, forcing, terrain)
        active = step >= 2
        nonzero = float(jnp.abs(tend.temperature).max()) > 0.0
        assert nonzero == active, f"step {step}"
        assert bool(jnp.all(jnp.isfinite(tend.specific_humidity)))
        assert int(diagnostics["rescu"].steps_done) == step + 1
    # Post-activation: precip non-negative, cloud fraction in [0, 1].
    res = diagnostics["rescu"]
    assert float(res.precip.min()) >= 0.0
    cf = diagnostics["clouds"].cloud_fraction
    assert 0.0 <= float(cf.min()) and float(cf.max()) <= 1.0


@pytest.mark.skipif(not _HAVE_WEIGHTS, reason="exported weights not on this host")
def test_term_l38_extension_window_matches_l30():
    """On an extended grid the NN acts on the bottom 30 levels only.

    A 38-level column whose bottom 30 levels equal a 30-level column
    must produce bit-identical tendencies there, zeros on the top 8
    extension levels, and zero cloud above the NN window.
    """
    from jcm.forcing import ForcingData
    from jcm.physics.clouds.cloud_data import CloudData
    from jcm.physics.convection.rescu.term import ResCuConvection
    from jcm.physics.convection.rescu.types import ResCuData
    from jcm.physics_interface import PhysicsState
    from jcm.terrain import TerrainData
    from jcm.utils import get_coords

    term = ResCuConvection(
        super_weights=f"{_PORT}/weights/rescu_super_epoch099.npz",
        cloud_weights=f"{_PORT}/weights/nn_cloud.npz",
        norms=f"{_PORT}/weights/rescu_norms.npz",
    )
    coords = get_coords(
        np.linspace(0.0, 1.0, 31), spectral_truncation=21,
    )
    term.cache_coords(coords)
    nodal = coords.horizontal.nodal_shape
    ncols = nodal[0] * nodal[1]
    forcing = ForcingData.zeros(nodal)
    terrain = TerrainData.aquaplanet(coords)

    lev = jnp.linspace(0.0, 1.0, 30)[:, None]
    t30 = jnp.broadcast_to(200.0 + 95.0 * lev ** 1.2, (30, ncols))
    q30 = jnp.broadcast_to(0.016 * lev ** 3, (30, ncols))
    z30 = jnp.broadcast_to(9.8 * 32000.0 * (1 - lev) ** 1.5, (30, ncols))
    ph30 = jnp.broadcast_to(
        jnp.linspace(100.0, 1.0e5, 31)[:, None], (31, ncols))

    def build(ext):
        etop = jnp.broadcast_to(
            230.0 * jnp.ones((ext, 1)), (ext, ncols)) if ext else None
        cat = (lambda top, low: jnp.concatenate([top, low], axis=0)) \
            if ext else (lambda top, low: low)
        state = PhysicsState(
            u_wind=jnp.zeros((30 + ext, ncols)),
            v_wind=jnp.zeros((30 + ext, ncols)),
            temperature=cat(etop, t30),
            specific_humidity=cat(
                jnp.full((ext, ncols), 3.0e-6) if ext else None, q30),
            geopotential=cat(
                jnp.full((ext, ncols), 9.8 * 6.0e4) if ext else None, z30),
            normalized_surface_pressure=jnp.ones((ncols,)),
            tracers={"qc": jnp.zeros((30 + ext, ncols)),
                     "qi": jnp.zeros((30 + ext, ncols))},
        )
        if ext:
            ph = jnp.concatenate([
                jnp.broadcast_to(
                    jnp.linspace(0.02, 100.0, ext + 1)[:-1, None],
                    (ext, ncols)),
                ph30], axis=0)
        else:
            ph = ph30
        diags = {
            "_dt_seconds": 1800.0,
            "pressure_full": (ph[1:] + ph[:-1]) / 2,
            "pressure_half": ph,
            "clouds": CloudData.zeros((ncols,), 30 + ext),
            "rescu": ResCuData.zeros((ncols,), 30, applied_nlev=30 + ext),
        }
        return state, diags

    s30, d30 = build(0)
    s38, d38 = build(8)
    for _ in range(3):
        t30_out, d30 = term(s30, d30, forcing, terrain)
        t38_out, d38 = term(s38, d38, forcing, terrain)

    np.testing.assert_array_equal(
        np.asarray(t38_out.temperature[8:]), np.asarray(t30_out.temperature))
    np.testing.assert_array_equal(
        np.asarray(t38_out.tracers["qc"][8:]),
        np.asarray(t30_out.tracers["qc"]))
    assert float(jnp.abs(t38_out.temperature[:8]).max()) == 0.0
    assert float(jnp.abs(t38_out.specific_humidity[:8]).max()) == 0.0
    cf38 = d38["clouds"].cloud_fraction
    assert cf38.shape[0] == 38
    assert float(jnp.abs(cf38[:8]).max()) == 0.0
    np.testing.assert_array_equal(
        np.asarray(cf38[8:]), np.asarray(d30["clouds"].cloud_fraction))
    assert d38["rescu"].q_hist.shape[0] == 30
    # applied-tendency diagnostics live at model levels, zero above the window
    assert d38["rescu"].dq_applied.shape[0] == 38
    assert float(jnp.abs(d38["rescu"].dq_applied[:8]).max()) == 0.0


def test_term_cam5_remap_orientation_and_window():
    """vertical_remap='cam5' on a 47-level TOP-FIRST column (index 0 = model
    top, as the physics frame is): the applied tendencies must be zero above
    the CAM5 lid (2.26 hPa) and non-zero in the troposphere, the diagnosed
    surface precip must be finite, and the NN-frame pressures must increase
    with index (top-first) and end at the surface pressure.
    """
    from jcm.forcing import ForcingData
    from jcm.physics.convection.rescu.term import ResCuConvection, _NN_LEVS
    from jcm.physics.echam.echam_levels import get_echam_levels
    from jcm.physics_interface import PhysicsState
    from jcm.terrain import TerrainData
    from jcm.utils import get_coords

    term = ResCuConvection(
        super_weights=f"{_PORT}/weights/rescu_super_epoch099.npz",
        cloud_weights=f"{_PORT}/weights/nn_cloud.npz",
        norms=f"{_PORT}/weights/rescu_norms.npz",
        seed_steps=0, vertical_remap="cam5",
    )
    l47 = get_echam_levels(47)
    coords = get_coords(np.asarray(l47.b_boundaries) * 0 + np.linspace(0.0, 1.0, 48),
                        spectral_truncation=21)
    term.cache_coords(coords)
    nodal = coords.horizontal.nodal_shape
    ncols = nodal[0] * nodal[1]
    ps = 1.0e5
    ph = np.asarray(l47.a_boundaries) + np.asarray(l47.b_boundaries) * ps   # (48,) top-first
    assert ph[0] < ph[-1] and abs(ph[-1] - ps) < 1.0
    pf = 0.5 * (ph[:-1] + ph[1:])
    lnp = np.log(np.maximum(pf, 1.0))
    # a plausible top-first column: warm & moist at the surface, cold aloft
    sig = pf / ps
    t = 300.0 - 70.0 * (1 - sig) ** 0.6 * (sig > 0.1) - (sig <= 0.1) * (30.0 + 40.0 * (0.1 - sig) / 0.1)
    t = np.clip(t, 180.0, 300.0)
    q = 0.018 * sig ** 3
    z = 287.0 * 260.0 * np.log(ps / np.maximum(pf, 1.0))
    B = lambda a: jnp.broadcast_to(jnp.asarray(a, jnp.float32)[:, None], (47, ncols))  # noqa: E731
    state = PhysicsState(
        u_wind=jnp.zeros((47, ncols)), v_wind=jnp.zeros((47, ncols)),
        temperature=B(t), specific_humidity=B(q), geopotential=B(z),
        normalized_surface_pressure=jnp.ones((ncols,)),
        tracers={"qc": jnp.zeros((47, ncols)), "qi": jnp.zeros((47, ncols))},
    )
    diags = {
        "_dt_seconds": 1800.0,
        "pressure_full": B(pf),
        "pressure_half": jnp.broadcast_to(jnp.asarray(ph, jnp.float32)[:, None], (48, ncols)),
    }
    forcing = ForcingData.zeros(nodal)
    terrain = TerrainData.aquaplanet(coords)
    tend, out = term(state, diags, forcing, terrain)
    dq = np.asarray(tend.specific_humidity); dT = np.asarray(tend.temperature)
    assert dq.shape == (47, ncols) and np.isfinite(dq).all() and np.isfinite(dT).all()
    above_lid = pf < 225.5                     # above the CAM5 top interface
    assert above_lid.sum() >= 5, above_lid.sum()
    assert np.abs(dT[above_lid]).max() == 0.0, "tendency leaked above the CAM5 lid"
    assert np.abs(dT[~above_lid]).max() > 0.0, "no tendency in the troposphere"
    # the remapped NN-frame column: CAM5 half levels from the CAM5 table + ps
    cam = get_echam_levels(_NN_LEVS)
    ph_nn = np.asarray(cam.a_boundaries) + np.asarray(cam.b_boundaries) * ps
    assert np.all(np.diff(ph_nn) > 0) and abs(ph_nn[-1] - ps) < 1.0
    carry = out["rescu"]
    assert np.asarray(carry.precip).shape == (ncols,) and np.isfinite(np.asarray(carry.precip)).all()
    # applied-tendency diagnostics are at MODEL levels (47), zero above the lid
    assert np.asarray(carry.dq_applied).shape == (47, ncols)
    assert np.abs(np.asarray(carry.dq_applied)[above_lid]).max() == 0.0

"""rescu_wind.py (2026-11-26, user: "we should have a du/dt and dv/dt NN ... either independently or has bridges to the residual blocks of ResCu ...
you can test a wind NN without training, start from the one-day checkpoint, using a 2-day window").

A small trainable network that gives the moist physics a wind tendency, which ResCu does not have (its outputs are heating, moistening, cloud water and
ice). SPCAM cannot supply labels for it: its 2-D cloud-resolving model returns no momentum tendency to the large-scale model (crm_physics.F90 sets
ptend%lu = ptend%lv = .FALSE. unless CRM3D), and the two training archives hold the winds UL, VL but no physics wind tendency. So this net starts at
ZERO output (last layer initialised to zero: the model is unchanged until it is trained) and is trained online only, through the differentiable model,
like the wind tendencies of the NeuralGCM network.

Per column, on the 30 CAM5 levels at the bottom of the model column (the frame of ResCu; zero tendency above):
  inputs  (6 channels x 30 levels): u, v, ResCu heating (dt_applied), ResCu moistening (dq_applied, as a heating), temperature, pressure
  network : 1-D convolution in the vertical (kernel 3), `width` channels, `n_blocks` residual blocks, no batch norm
  outputs : du/dt, dv/dt  [m s-2]  = out_scale x the last layer, capped at +-tend_cap
The bridge to ResCu is through its outputs: the heating and moistening of the same time step are inputs, and the gradient of the loss flows back
through them into ResCu (detach_rescu_inputs=true cuts that path).
conserve_column=true (default) removes the mass-weighted column mean of each tendency, so the net moves momentum between levels and creates none;
the exchange with the surface stays with the host's surface drag. This is the momentum analogue of ResCu's column energy constraint.

The weights live in `net_params` (an nnx.Param), so the trainer's selector (path contains "net_params") trains them with ResCu without a trainer change;
they are under the key "wind", so the cloud-weights freeze (key "cloud") does not touch them.
top_pressure (Pa, default 0 = off; 2026-11-27): no wind-net tendency where the full-level pressure is below top_pressure. Reason: in the first one-year
test of the wind net trained at lr 1e-3 (c5l2vep1q) its tendency grew at 14 to 25 hPa on the equator and the zonal wind there reached 637 m/s on day 200;
the wind term of the training loss only counts levels below 100 hPa (--wind-top-hpa 100), so nothing held the net back above.
  top_after_conserve=false (default; user 2026-11-27: "when clip 100hPa, how can you get constrain in training", "ok, do restart the wind training"): the
    mask m (1 where p >= top_pressure) comes FIRST and the column mean is removed over the unmasked levels only,
        y_k = m_k (y_k - sum_j m_j y_j dp_j / sum_j m_j dp_j),
    so the tendency is zero above the limit AND the column sum is exactly zero (before the cap). Same formula in training and in the tests.
  top_after_conserve=true: the first form (user: "when do the 1yr test, you clip <100hPa wind tendencies"), used only for the test c5l2vt100ep1q of the run
    trained without a limit: the tendency is set to zero above the limit after the full-column mean removal and the cap, so the column sum is not zero.
Hydra:  +physics.terms.rescu_wind._target_=rescu_wind.ResCuWindNet  [+physics.terms.rescu_wind.weights=/path/wind_<tag>.npz]
(PYTHONPATH includes runs/physics_ext; appended after the ResCu term so it reads the same step's heating). Diagnostics: "rescu_wind" = dict(dudt, dvdt).
"""
from typing import ClassVar

import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx

import jcm.constants as c
from jcm.forcing import ForcingData
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.terrain import TerrainData

_NN_LEVS = 30; _N_IN = 6


def init_wind_params(width=32, n_blocks=2, seed=0):
    """He-normal weights with a fixed seed; the output layer is zero, so a fresh net gives zero tendency."""
    r = np.random.RandomState(seed); p = {}
    he = lambda o, i: (r.randn(o, i, 3) * np.sqrt(2.0 / (i * 3))).astype(np.float32)
    p["in_w"] = he(width, _N_IN); p["in_b"] = np.zeros(width, np.float32)
    for k in range(n_blocks):
        p[f"b{k}_w1"] = he(width, width); p[f"b{k}_b1"] = np.zeros(width, np.float32)
        p[f"b{k}_w2"] = he(width, width); p[f"b{k}_b2"] = np.zeros(width, np.float32)
    p["out_w"] = np.zeros((2, width, 3), np.float32); p["out_b"] = np.zeros(2, np.float32)
    return p


def conv1d(x, w, b):
    """x (C_in, L, N), w (C_out, C_in, 3), b (C_out,): 'same' convolution along the level axis."""
    xp = jnp.pad(x, ((0, 0), (1, 1), (0, 0))); L = x.shape[1]
    y = sum(jnp.einsum("oc,ckn->okn", w[:, :, j], xp[:, j:j + L]) for j in range(3))
    return y + b[:, None, None]


def wind_net(p, x, n_blocks):
    h = jax.nn.relu(conv1d(x, p["in_w"], p["in_b"]))
    for k in range(n_blocks):
        r = jax.nn.relu(conv1d(h, p[f"b{k}_w1"], p[f"b{k}_b1"]))
        h = jax.nn.relu(h + conv1d(r, p[f"b{k}_w2"], p[f"b{k}_b2"]))
    return conv1d(h, p["out_w"], p["out_b"])                                  # (2, L, N)


class ResCuWindNet(PhysicsTerm):
    name: ClassVar[str] = "rescu_wind"
    category: ClassVar[str] = "convective_momentum_transport"
    requires: ClassVar[tuple[str, ...]] = ("rescu", "pressure_full", "pressure_half")
    provides: ClassVar[tuple[str, ...]] = ("rescu_wind",)

    def __init__(self, weights: str = "", width: int = 32, n_blocks: int = 2, seed: int = 0, out_scale: float = 1.0e-4, tend_cap: float = 2.0e-3,
                 conserve_column: bool = True, detach_rescu_inputs: bool = False, top_pressure: float = 0.0, top_after_conserve: bool = False, *, rngs=None):
        if weights:
            with np.load(weights) as d: p = {k: np.asarray(d[k], np.float32) for k in d.files}
            n_blocks = sum(1 for k in p if k.endswith("_w1")); width = int(p["in_w"].shape[0])
        else:
            p = init_wind_params(int(width), int(n_blocks), int(seed))
        self.net_params = nnx.Param({"wind": {k: jnp.asarray(v) for k, v in p.items()}})
        self._n_blocks = int(n_blocks); self.out_scale = float(out_scale); self.tend_cap = float(tend_cap)
        self._conserve = bool(conserve_column); self._detach = bool(detach_rescu_inputs); self._top_pressure = float(top_pressure); self._top_after = bool(top_after_conserve)

    def initial_carry_state(self, coords):
        return {}

    def __call__(self, state: PhysicsState, diagnostics: dict, forcing: ForcingData, terrain: TerrainData):
        shape = state.temperature.shape; nlev = shape[0]; ncols = int(np.prod(shape[1:])); ext = nlev - _NN_LEVS
        if ext < 0: raise ValueError(f"rescu_wind needs at least the 30 CAM5 levels; got nlev={nlev}")
        cols = lambda x: jnp.reshape(x, (nlev, ncols))[ext:]
        rc = diagnostics["rescu"]; q1 = cols(rc.dt_applied); q2 = cols(rc.dq_applied)
        if self._detach: q1 = jax.lax.stop_gradient(q1); q2 = jax.lax.stop_gradient(q2)
        p_full = cols(diagnostics["pressure_full"]); p_half = jnp.reshape(diagnostics["pressure_half"], (nlev + 1, ncols)); pdel = (p_half[1:] - p_half[:-1])[ext:]
        x = jnp.stack([cols(state.u_wind) / 20.0, cols(state.v_wind) / 20.0, q1 * (86400.0 / 10.0), q2 * (c.alhc / c.cpd * 86400.0 / 10.0),
                       (cols(state.temperature) - 250.0) / 40.0, p_full / 1.0e5], axis=0)                 # (6, 30, ncols)
        y = self.out_scale * wind_net(self.net_params.get_value()["wind"], x, self._n_blocks)          # (2, 30, ncols)  m s-2
        m = jnp.where(p_full < self._top_pressure, 0.0, 1.0) if (self._top_pressure > 0.0 and not self._top_after) else jnp.ones_like(p_full)   # (30, ncols)
        y = y * m[None]
        if self._conserve: y = (y - jnp.sum(y * pdel[None], axis=1, keepdims=True) / jnp.maximum(jnp.sum(m * pdel, axis=0), 1.0)[None, None]) * m[None]
        y = jnp.clip(y, -self.tend_cap, self.tend_cap)
        if self._top_pressure > 0.0 and self._top_after: y = jnp.where((p_full < self._top_pressure)[None], 0.0, y)   # test-only clip, after the conservation
        full = lambda t: jnp.reshape(jnp.concatenate([jnp.zeros((ext, ncols), t.dtype), t], axis=0) if ext else t, shape)
        dudt = full(y[0]); dvdt = full(y[1]); zeros = jnp.zeros_like(state.temperature)
        tendency = PhysicsTendency(u_wind=dudt, v_wind=dvdt, temperature=zeros, specific_humidity=zeros,
                                   tracers={k: jnp.zeros_like(t) for k, t in state.tracers.items()})
        return tendency, {**diagnostics, "rescu_wind": {"dudt": dudt, "dvdt": dvdt}}

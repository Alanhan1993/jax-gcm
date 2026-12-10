"""ECHAM's per-tile surface coupling and the land skin energy balance (#979).

Heat and moisture couple to the surface tile by tile (``richtmyer_land``,
``_ocean``, ``_ice``, then ``blend_zq_zt``); the land tile's skin temperature
is solved with the lowest level (``update_surfacetemp``). The coefficients
themselves are pinned against the compiled Fortran in
``jcm/physics/surface/echam/jsbach_land_test.py``; this module checks what
the port builds from them: the column budget, the land budget, the
evaporation regimes and the derivatives.
"""

from __future__ import annotations

import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jcm.constants as c
from jcm.physics.surface.echam import jsbach_land as jl
from jcm.testing import check_gradients
from .matrix_solver import (
    _surface_air_density, heat_variable, setup_matrix_system, surface_heat_variable,
    solve_tridiagonal_single, vertical_diffusion_step,
)
from .vertical_diffusion import vertical_diffusion_column
from .vertical_diffusion_test import _make_marine_bl_state, uniform_conductances
from .vertical_diffusion_types import LandBalanceInputs, SurfaceTiles, VDiffParameters

DT = 720.0


@contextlib.contextmanager
def float64():
    with jax.enable_x64(True):
        yield


def _land_column(ncol=1, t_skin=305.0, rh=0.3, wind=4.0, land=1.0, water=0.0, ice=0.0):
    """Build a boundary-layer column over (mostly) land, the skin at ``t_skin``."""
    state = _make_marine_bl_state(ncol=ncol, sst_offset=0.0, wind=wind, rh=rh)
    frac = jnp.tile(jnp.asarray([[water, ice, land]], state.temperature.dtype), (ncol, 1))
    t_sfc = jnp.stack([state.surface_temperature[:, 0],
                       jnp.minimum(state.surface_temperature[:, 0], 271.38),
                       jnp.full(ncol, t_skin, state.temperature.dtype)], axis=1)
    return state._replace(
        surface_fraction=frac, surface_temperature=t_sfc,
        roughness_length=jnp.tile(jnp.asarray([[1e-4, 1e-3, 0.05]]), (ncol, 1)),
        roughness_heat=jnp.tile(jnp.asarray([[4.9e-5, 1e-3, 0.05]]), (ncol, 1)),
        surface_sublimation_fraction=jnp.zeros((ncol, 3)).at[:, 1].set(1.0),
    )


def _with_factors(state, *, w, h, veg=0.3, gc=0.015, chu=0.02):
    """Give the land tile JSBACH's factors for root/upper fill ``w``/``h``."""
    n = state.temperature.shape[0]
    qs = jnp.asarray(_qsat(state.surface_temperature[:, 2], state.pressure_half[:, -1]))
    cair, csat, _ = jl.humidity_factors(
        jnp.full(n, h), jnp.full(n, w), jnp.zeros(n), jnp.zeros(n), jnp.full(n, veg),
        jnp.full(n, gc), jnp.full(n, chu), state.qv[:, -1], qs, jl.JsbachLandParameters())
    ones = jnp.ones(n)
    return state._replace(surface_cair=jnp.stack([ones, ones, cair], 1),
                          surface_csat=jnp.stack([ones, ones, csat], 1),
                          surface_wetness=jnp.stack([ones, ones, csat], 1)), cair, csat


def _qsat(t, p):
    from jcm.physics.thermodynamics import saturation_specific_humidity
    return saturation_specific_humidity(t, p)


def _land_inputs(state, *, sw=600.0, lw=350.0, t_soil=300.0, snow=0.0, glacier=0.0, capped=False):
    n = state.temperature.shape[0]
    p = jl.JsbachLandParameters()
    cap, lam = jl.top_layer_thermal_properties(jnp.full(n, snow), jnp.full(n, glacier), p)
    return LandBalanceInputs(
        temperature=state.surface_temperature[:, 2], soil_temperature=jnp.full(n, t_soil),
        saturation_slope=jnp.zeros(n), net_shortwave=jnp.full(n, sw),
        longwave_down=jnp.full(n, lw), emissivity=jnp.full(n, 0.95),
        heat_capacity=cap, conductance=lam, melt_capped=jnp.full(n, capped), params=p)


def _with_snow(state, snow):
    """Set the land's sublimating share, the snow cover the balance charges with als."""
    return state._replace(surface_sublimation_fraction=(
        state.surface_sublimation_fraction.at[:, 2].set(snow)))


def _kinetic_energy_loss(state, tend, dt=DT):
    """``½(|u|² − |u_new|²)`` [J/kg] (ncol, nlev): the heat ECHAM's ``zdis`` adds."""
    u, v = np.asarray(state.u), np.asarray(state.v)
    un = u + dt * np.asarray(tend.u_tendency)
    vn = v + dt * np.asarray(tend.v_tendency)
    return 0.5 * (u ** 2 + v ** 2 - un ** 2 - vn ** 2)


def _column_integrals(state, tend, dt=DT):
    """Column moisture change and the column heating the surface supplied.

    The heating is the change of the column's ``c_p·T`` (ECHAM's moist
    ``c_pd·(1 + vtmpc2·q)``) less the kinetic energy the momentum diffusion
    turned into heat (ECHAM's ``zdis``): what remains is the surface's
    sensible heat flux.
    """
    dm = np.asarray(state.air_mass)
    cp = c.cpd * (1.0 + c.vtmpc2 * np.asarray(state.qv))
    heating = (cp * np.asarray(tend.temperature_tendency)
               - _kinetic_energy_loss(state, tend, dt) / dt)
    return (np.sum(dm * np.asarray(tend.qv_tendency), axis=1),
            np.sum(dm * heating, axis=1))


class TestPerTileCoupling:

    def _tiles(self, state, frac, c_h=(0.03, 0.01, 0.02)):
        n = state.temperature.shape[0]
        ch = jnp.tile(jnp.asarray([c_h]), (n, 1))
        t_s = jnp.tile(jnp.asarray([[300.0, 271.38, 295.0]]), (n, 1))
        return SurfaceTiles(
            fraction=jnp.tile(jnp.asarray([frac]), (n, 1)), exchange_heat=ch,
            exchange_moisture=ch, cair=jnp.ones((n, 3)), csat=jnp.ones((n, 3)),
            temperature=t_s, saturation_humidity=_qsat(t_s, state.pressure_half[:, -1:]),
            sublimation_fraction=jnp.zeros((n, 3)).at[:, 1].set(1.0))

    def test_a_single_tile_is_the_robin_row(self):
        """With one tile, the Richtmyer–Morton elimination IS the Robin row.

        Re-derives the pre-#979 collapsed coupling for the cells where the two
        agree: ``(R + tp2·k·X_s)/(D + k)`` is the bottom row of the matrix with
        ``k`` on the diagonal and ``tp2·k·X_s`` on the right-hand side, so a
        pure-ocean (or pure-land, prescribed) column is unchanged to round-off.
        """
        with float64():
            state = _make_marine_bl_state(ncol=2, sst_offset=4.0, wind=8.0)
            params = VDiffParameters.default()
            kk = uniform_conductances(state, 6.0)
            tiles = self._tiles(state, (1.0, 0.0, 0.0))
            tend, fluxes, _ = vertical_diffusion_step(
                state, params, kk, DT, surface_tiles=tiles)

            ms = setup_matrix_system(state, params, kk, DT)
            rho = _surface_air_density(state)
            k = DT * params.tpfac1 * rho * tiles.exchange_heat[:, 0] / state.air_mass[:, -1]
            # Heat is the dry static energy over c_pd, whose surface value is
            # T_s·(1 + vtmpc2·q_s) (ECHAM's zcptw).
            sfc_heat = surface_heat_variable(tiles.temperature[:, 0],
                                             tiles.saturation_humidity[:, 0])
            for ivar, imat, target in ((2, 1, sfc_heat),
                                       (3, 2, tiles.saturation_humidity[:, 0])):
                b = ms.matrix_coeffs[:, :, 1, imat].at[:, -1].add(k)
                d = ms.rhs_vectors[:, :, ivar].at[:, -1].add(params.tpfac2 * k * target)
                bb = solve_tridiagonal_single(ms.matrix_coeffs[:, :, 0, imat], b,
                                              ms.matrix_coeffs[:, :, 2, imat], d)
                x_old = heat_variable(state) if ivar == 2 else state.qv
                robin = (bb + params.tpfac3 * x_old - x_old) / DT
                if ivar == 2:
                    robin = ((robin + _kinetic_energy_loss(state, tend) / (c.cpd * DT))
                             / (1.0 + c.vtmpc2 * state.qv))
                got = tend.temperature_tendency if ivar == 2 else tend.qv_tendency
                np.testing.assert_allclose(got, robin, rtol=1e-10, atol=1e-16)

    def test_mixed_tiles_close_the_column_budget_against_their_own_fluxes(self):
        """Each tile's flux is taken against its own lowest-level value, and the
        column receives exactly the fraction-weighted sum (ECHAM's ``pev_vdiff``).

        Also measures the gain over the collapsed row for a 60/40 water/ice
        cell: the fluxes differ at the O(k/D) the design page quotes.
        """
        with float64():
            state = _make_marine_bl_state(ncol=1, sst_offset=4.0, wind=8.0)
            params = VDiffParameters.default()
            kk = uniform_conductances(state, 6.0)
            tiles = self._tiles(state, (0.6, 0.4, 0.0))
            tend, fluxes, _ = vertical_diffusion_step(
                state, params, kk, DT, surface_tiles=tiles)
            col_q, col_t = _column_integrals(state, tend)
            np.testing.assert_allclose(col_q, fluxes.evaporation, rtol=1e-10)
            np.testing.assert_allclose(col_t, fluxes.sensible_heat, rtol=1e-10)
            # Collapsed row (k_grid = Σ f k, flux-weighted target): a different
            # bottom value, so a different flux.
            ms = setup_matrix_system(state, params, kk, DT)
            rho = _surface_air_density(state)
            k_t = (DT * params.tpfac1 * rho / state.air_mass[:, -1])[:, None] * tiles.exchange_moisture
            k_g = jnp.sum(tiles.fraction * k_t, axis=1)
            q_g = jnp.sum(tiles.fraction * k_t * tiles.saturation_humidity, axis=1) / k_g
            b = ms.matrix_coeffs[:, :, 1, 2].at[:, -1].add(k_g)
            d = ms.rhs_vectors[:, :, 3].at[:, -1].add(params.tpfac2 * k_g * q_g)
            bb = solve_tridiagonal_single(ms.matrix_coeffs[:, :, 0, 2], b,
                                          ms.matrix_coeffs[:, :, 2, 2], d)
            e_collapsed = float(rho[0] * k_g[0] / k_t[0, 0] * tiles.exchange_moisture[0, 0]
                                * params.tpfac1 * (params.tpfac2 * q_g[0] - bb[0, -1]))
            rel = abs(float(fluxes.evaporation[0]) - e_collapsed) / abs(e_collapsed)
            assert 1e-4 < rel < 0.2, rel


class TestLandEnergyBalance:

    def _run(self, state, land, params=None):
        return vertical_diffusion_column(state, params or VDiffParameters.default(), DT, land=land)

    @pytest.mark.parametrize("w,h", [(0.1, 0.05), (0.6, 0.6), (0.95, 0.99)])
    def test_budget_closes_per_step(self, w, h):
        """Storage = Rn − SH − LH − G to round-off; no melt term without snow.

        ``update_surfacetemp`` solves the balance with the fluxes the column
        then receives (same E, F, same implicit values), so the residual the
        melt diagnostic carries is zero away from a melt cap.
        """
        with float64():
            state, _, _ = _with_factors(_land_column(t_skin=305.0), w=w, h=h)
            tend, diag = self._run(state, _land_inputs(state))
            lb = diag.land_balance
            np.testing.assert_allclose(lb.melt_heat_flux, 0.0, atol=1e-8)
            closure = lb.net_radiation - lb.sensible_heat_flux - lb.latent_heat_flux \
                - lb.ground_heat_flux - lb.heat_storage
            np.testing.assert_allclose(closure, 0.0, atol=1e-8)
            # A pure-land column: the grid flux is the land tile's, and the
            # column receives it exactly.
            col_q, col_t = _column_integrals(state, tend)
            np.testing.assert_allclose(diag.surface_fluxes.sensible_heat, lb.sensible_heat_flux, rtol=1e-12)
            np.testing.assert_allclose(col_t, lb.sensible_heat_flux, rtol=1e-9)
            np.testing.assert_allclose(col_q, lb.evaporation, rtol=1e-9, atol=1e-15)
            assert abs(float(lb.temperature[0]) - 305.0) > 1.0e-3   # the skin moved

    def test_a_dry_hot_column_stops_evaporating_and_heats_while_a_wet_one_cools(self):
        """The #979 mechanism, in one column under the same midday forcing.

        Dry (root zone below wilting, bare soil whose h·q_s < q_a): JSBACH's
        factors vanish, so E = 0 exactly and the absorbed energy leaves as
        sensible heat with a hotter skin. Wet: the soil and the canopy
        evaporate, the skin stays cooler and the Bowen ratio falls.
        """
        with float64():
            dry, cair_d, csat_d = _with_factors(_land_column(t_skin=308.0, rh=0.3), w=0.1, h=0.05)
            wet, cair_w, csat_w = _with_factors(_land_column(t_skin=308.0, rh=0.3), w=0.95, h=0.99)
            assert float(csat_d[0]) == 0.0 and float(cair_d[0]) == 0.0
            _, dd = self._run(dry, _land_inputs(dry, sw=800.0))
            _, dw = self._run(wet, _land_inputs(wet, sw=800.0))
            assert float(dd.land_balance.evaporation[0]) == 0.0
            assert float(dw.land_balance.evaporation[0]) > 5e-5      # > 4 mm/d
            assert float(dd.land_balance.temperature[0]) > float(dw.land_balance.temperature[0]) + 1.0
            assert float(dd.land_balance.sensible_heat_flux[0]) > float(dw.land_balance.sensible_heat_flux[0])

    def test_snow_holds_the_skin_at_the_melting_point(self):
        """A capped (snow-covered) surface under strong sunshine stays at tmelt and
        the excess goes into melt; without the cap it would warm past it.
        """
        with float64():
            state, _, _ = _with_factors(_land_column(t_skin=272.9, rh=0.6), w=0.9, h=0.9)
            state = _with_snow(state, 0.3)
            _, free = self._run(state, _land_inputs(state, sw=900.0, t_soil=272.0, snow=0.3))
            _, cap = self._run(state, _land_inputs(state, sw=900.0, t_soil=272.0, snow=0.3,
                                                   capped=True))
            assert float(free.land_balance.temperature[0]) > c.tmelt + 0.1
            np.testing.assert_allclose(cap.land_balance.temperature, c.tmelt, rtol=1e-12)
            assert float(cap.land_balance.melt_heat_flux[0]) > 10.0
            np.testing.assert_allclose(free.land_balance.melt_heat_flux, 0.0, atol=1e-8)

    def test_gradients_through_the_hinge_and_the_implicit_solve(self):
        """Derivatives of the skin temperature and fluxes w.r.t. the step-start skin,
        the lowest-level humidity and the soil fill.

        * dry column, hinge inactive: the reference derivative of E w.r.t. the
          soil fill is zero; with the surrogate it is finite and live
          (adjoint-consistent);
        * wet column, away from every switch, reference derivatives (widths
          0): AD agrees with a central difference through the whole implicit
          solve and the energy balance.
        """
        def make(w, h, widths):
            p = jl.JsbachLandParameters() if widths else jl.JsbachLandParameters(
                hinge_width=0.0, stress_width=0.0, melt_width=0.0)

            def f(t_skin, q_low, fill):
                base = _land_column(t_skin=308.0, rh=0.3)
                st = base._replace(
                    surface_temperature=base.surface_temperature.at[:, 2].set(t_skin),
                    qv=base.qv.at[:, -1].set(q_low))
                qs = _qsat(st.surface_temperature[:, 2], st.pressure_half[:, -1])
                n = 1
                hh = jl.bare_soil_relative_humidity(fill * h / w)
                cair, csat, _ = jl.humidity_factors(
                    hh, fill, jnp.zeros(n), jnp.zeros(n), jnp.full(n, 0.3), jnp.full(n, 0.015),
                    jnp.full(n, 0.02), q_low, qs, p)
                ones = jnp.ones(n)
                st = st._replace(surface_cair=jnp.stack([ones, ones, cair], 1),
                                 surface_csat=jnp.stack([ones, ones, csat], 1))
                land = _land_inputs(st)._replace(params=p)
                _, d = vertical_diffusion_column(st, VDiffParameters.default(), DT, land=land)
                lb = d.land_balance
                return lb.temperature, lb.evaporation, lb.sensible_heat_flux
            return f

        with float64():
            base = _land_column(t_skin=308.0, rh=0.3)
            q0 = base.qv[:, -1]
            f_dry = make(0.1, 0.05, widths=True)
            check_gradients(f_dry, (jnp.full(1, 308.0), q0, jnp.full(1, 0.1)),
                            reference="adjoint", live_inputs=("[0]", "[1]", "[2]"))
            f_wet = make(0.95, 0.99, widths=False)
            # 3e-4: the reference is the central difference at a relative step
            # of 2.5e-4, whose truncation (the q_low curvature of the closure's
            # stability functions) is ~1e-4; at 1e-5 the difference matches AD
            # to 1e-7.
            check_gradients(f_wet, (jnp.full(1, 308.0), q0, jnp.full(1, 0.95)), rtol=3e-4)


class TestTerm:
    """``TteTkeVerticalDiffusion`` with the land tile, as the ECHAM package runs it."""

    def _inputs(self, columns):
        """Term inputs for a list of (soil fill, snow cover, glacier, skin) land columns."""
        from types import SimpleNamespace

        from jcm.forcing import ForcingData
        from jcm.physics.clouds.cloud_data import CloudData
        from jcm.physics.radiation import SURFACE_OPTICS_KEY
        from jcm.physics.surface.echam.surface_types import SurfaceData
        from jcm.physics_interface import PhysicsState
        from .vertical_diffusion_types import VerticalDiffusionData

        n = len(columns)
        fill, snow, glac, skin = (jnp.asarray([col[i] for col in columns]) for i in range(4))
        vs = _make_marine_bl_state(ncol=n, sst_offset=0.0, wind=5.0, rh=0.4)
        nlev = vs.u.shape[1]
        tc = lambda a: jnp.asarray(a).T  # noqa: E731
        state = PhysicsState(
            u_wind=tc(vs.u), v_wind=tc(vs.v), temperature=tc(vs.temperature),
            specific_humidity=tc(vs.qv), geopotential=tc(vs.geopotential),
            normalized_surface_pressure=jnp.ones((n,)),
            tracers={"qc": jnp.zeros((nlev, n)), "qi": jnp.zeros((nlev, n))})
        diagnostics = {
            "_dt_seconds": DT,
            "pressure_full": tc(vs.pressure_full), "pressure_half": tc(vs.pressure_half),
            "height_full": tc(vs.height_full), "height_half": tc(vs.height_half),
            "surface": SurfaceData.zeros((n,), nlev).copy(
                roughness_length=jnp.full((n,), 0.05), land_surface_temperature=skin),
            "clouds": CloudData.zeros((n,), nlev),
            "vertical_diffusion": VerticalDiffusionData.zeros((n,), nlev).copy(
                tke=jnp.full((nlev, n), 1.0),
                surface_exchange_heat=jnp.full((n, 3), 0.02)),
            "radiation": SimpleNamespace(surface_sw_down=jnp.full((n,), 700.0),
                                         surface_lw_down=jnp.full((n,), 380.0)),
            SURFACE_OPTICS_KEY: {"land_albedo": jnp.full((n,), 0.25),
                                 "land_emissivity": jnp.full((n,), 0.95)},
        }
        forcing = ForcingData.zeros((n,)).copy(
            stl_am=jnp.full((n,), 298.0), soilw_am=fill, soilw_rel=fill, snowc_am=snow,
            glacier_fraction=glac, forest_fraction=jnp.full((n,), 0.4),
            sea_surface_temperature=jnp.full((n,), 295.0))
        terrain = SimpleNamespace(fmask=jnp.ones((n,)))
        return state, diagnostics, forcing, terrain

    COLUMNS = [(0.1, 0.0, 0.0, 310.0), (0.9, 0.0, 0.0, 300.0), (0.5, 0.6, 0.2, 272.0)]

    def test_columns_agree_alone_and_in_a_batch(self):
        """The land tile is column-local: a 3-column batch equals each column alone."""
        from .vertical_diffusion import TteTkeVerticalDiffusion

        term = TteTkeVerticalDiffusion()
        _, batch = term(*self._inputs(self.COLUMNS))
        for i, col in enumerate(self.COLUMNS):
            _, one = term(*self._inputs([col]))
            for field in ("land_surface_temperature", "land_latent_heat_flux",
                          "ground_heat_flux", "cair", "csat", "water_stress_factor"):
                np.testing.assert_allclose(getattr(one["surface"], field)[0],
                                           getattr(batch["surface"], field)[i],
                                           rtol=2e-5, atol=1e-6, err_msg=field)

    def test_term_publishes_a_closed_land_budget(self):
        """Every published land field is filled, and the budget closes from output alone."""
        from .vertical_diffusion import TteTkeVerticalDiffusion

        _, out = TteTkeVerticalDiffusion()(*self._inputs(self.COLUMNS))
        sf = out["surface"]
        residual = (sf.land_net_radiation - sf.land_sensible_heat_flux - sf.land_latent_heat_flux
                    - sf.ground_heat_flux - sf.snow_melt_heat_flux - sf.land_heat_storage)
        np.testing.assert_allclose(residual, 0.0, atol=1e-2)   # float32 W/m2
        # dry hot: no evaporation; wet: evaporates; snowy/glacier: capped at tmelt
        assert float(sf.land_evaporation[0]) == 0.0
        assert float(sf.land_evaporation[1]) > 1e-5
        assert float(sf.land_surface_temperature[2]) <= c.tmelt + 1e-3
        assert float(sf.snow_melt_heat_flux[2]) > 0.0
        assert np.all(np.asarray(sf.canopy_conductance) > 0.0)


class TestLandAlbedoOfTheLastSolve:
    """The land absorbs the held shortwave through the albedo of the solve it came from (#979).

    The radiation holds ``surface_sw_down``/``_sw_up`` between solves and
    ``surface.land_albedo_at_solve`` beside them. A snow-covered skin that
    warms through the melting ramp between two solves has a lower albedo now
    than at the solve; the held downward flux still describes the solve, so
    absorbing it through the current albedo would put more energy into the land
    than the held upward flux leaves for the column to account for.
    """

    SNOW_COLUMN = (0.5, 0.6, 0.0, 272.0)
    SW_DOWN = 700.0

    @staticmethod
    def _albedo_at(skin):
        from jcm.physics.surface.echam.albedo import (
            EchamSurfaceAlbedoParameters, land_albedo,
        )
        return float(land_albedo(
            jnp.asarray(0.2), jnp.asarray(0.6), jnp.asarray(skin),
            EchamSurfaceAlbedoParameters()))

    def _term_inputs(self, held, current, solve_albedo):
        """Return term inputs whose held shortwave was solved with ``solve_albedo``."""
        from jcm.physics.radiation import SURFACE_OPTICS_KEY

        state, diagnostics, forcing, terrain = TestTerm()._inputs([self.SNOW_COLUMN])
        diagnostics["radiation"].surface_sw_up = jnp.full((1,), self.SW_DOWN * solve_albedo)
        diagnostics[SURFACE_OPTICS_KEY]["land_albedo"] = jnp.full((1,), current)
        diagnostics["surface"] = diagnostics["surface"].copy(
            land_albedo_at_solve=jnp.full((1,), held))
        return state, diagnostics, forcing, terrain

    def _run(self, monkeypatch, *inputs):
        from . import vertical_diffusion as vd

        seen = {}
        real = vd.vertical_diffusion_column

        def spy(*args, **kwargs):
            seen["net_shortwave"] = np.asarray(kwargs["land"].net_shortwave)
            return real(*args, **kwargs)

        monkeypatch.setattr(vd, "vertical_diffusion_column", spy)
        _, out = vd.TteTkeVerticalDiffusion()(*inputs)
        return seen["net_shortwave"], out["surface"]

    def test_the_land_absorbs_the_held_flux_through_the_albedo_of_its_solve(self, monkeypatch):
        cold, warm = self._albedo_at(268.0), self._albedo_at(274.0)
        assert cold - warm > 0.2, "the skin must cross the ramp between the solves"
        net, _ = self._run(monkeypatch, *self._term_inputs(held=cold, current=warm,
                                                           solve_albedo=cold))
        np.testing.assert_allclose(net, self.SW_DOWN * (1.0 - cold), rtol=1e-6)
        # The column budget closes: the all-land column's tile net is the held
        # downward flux less the held upward flux.
        np.testing.assert_allclose(net, self.SW_DOWN - self.SW_DOWN * cold, rtol=1e-6)

    def test_an_unset_slot_uses_the_current_albedo(self, monkeypatch):
        """A cold start, an older checkpoint or a radiation term that holds nothing."""
        warm = self._albedo_at(274.0)
        net, _ = self._run(monkeypatch, *self._term_inputs(held=0.0, current=warm,
                                                           solve_albedo=warm))
        np.testing.assert_allclose(net, self.SW_DOWN * (1.0 - warm), rtol=1e-6)

    def test_holding_the_solves_albedo_is_the_same_as_the_albedo_it_was_solved_with(
            self, monkeypatch):
        """Every land field of a held step equals the step whose albedo is the solve's."""
        cold, warm = self._albedo_at(268.0), self._albedo_at(274.0)
        _, held = self._run(monkeypatch, *self._term_inputs(held=cold, current=warm,
                                                            solve_albedo=cold))
        _, current = self._run(monkeypatch, *self._term_inputs(held=0.0, current=cold,
                                                               solve_albedo=cold))
        for name in ("land_surface_temperature", "land_net_radiation",
                     "land_sensible_heat_flux", "land_latent_heat_flux",
                     "ground_heat_flux", "snow_melt_heat_flux", "land_heat_storage"):
            np.testing.assert_array_equal(getattr(held, name), getattr(current, name),
                                          err_msg=name)


class TestPrescribedLandTemperature:
    """``land_temperature="prescribed"``: the fixed-land-temperature configuration."""

    def _term(self, mode="prescribed"):
        from jcm.physics.surface.echam.jsbach_land import JsbachLandParameters
        from .vertical_diffusion import TteTkeVerticalDiffusion
        return TteTkeVerticalDiffusion(land_params=JsbachLandParameters(land_temperature=mode))

    def test_control_skin_archive_reaches_the_implicit_land_boundary(self):
        state, diagnostics, forcing, terrain = TestTerm()._inputs(TestTerm.COLUMNS)
        skin = jnp.asarray([303., 297., 268.])
        forcing = forcing.copy(stl_am=jnp.full((3,), 280.), land_skin_temperature=skin)
        term = self._term()
        term.validate_forcing(forcing)
        _, out = term(state, diagnostics, forcing, terrain)
        np.testing.assert_allclose(out['surface'].land_surface_temperature, skin)
        np.testing.assert_allclose(forcing.stl_am, 280.)
        assert np.all(np.isfinite(out['surface'].land_energy_residual))

    def test_holds_the_forcing_temperature_and_publishes_an_open_budget(self):
        """Over several steps the skin is the forcing's land temperature exactly; the
        humidity factors are the prognostic tile's at the same skin; the budget
        diagnostics stay finite, with the residual ``Rn − SH − LH`` and no
        ground, melt or storage term.
        """
        inputs = TestTerm()._inputs(TestTerm.COLUMNS)
        state, diagnostics, forcing, terrain = inputs
        forcing = forcing.copy(stl_am=jnp.asarray([303.0, 297.0, 268.0]))
        term = self._term()
        for _ in range(3):
            _, out = term(state, diagnostics, forcing, terrain)
            sf = out["surface"]
            np.testing.assert_array_equal(np.asarray(sf.land_surface_temperature),
                                          np.asarray(forcing.stl_am))
            for name in ("land_net_radiation", "land_sensible_heat_flux",
                         "land_latent_heat_flux", "land_energy_residual", "land_evaporation"):
                assert np.all(np.isfinite(np.asarray(getattr(sf, name)))), name
            np.testing.assert_allclose(
                sf.land_energy_residual,
                sf.land_net_radiation - sf.land_sensible_heat_flux - sf.land_latent_heat_flux,
                atol=1e-3)
            for name in ("ground_heat_flux", "snow_melt_heat_flux", "land_heat_storage"):
                np.testing.assert_array_equal(np.asarray(getattr(sf, name)), 0.0)
            diagnostics = {**diagnostics, "surface": sf,
                           "vertical_diffusion": out["vertical_diffusion"]}
        # The same evaporation form: a prognostic tile carrying the same skin
        # forms the same factors.
        state0, diag0, forcing0, terrain0 = inputs
        diag0 = {**diag0, "surface": diag0["surface"].copy(
            land_surface_temperature=jnp.asarray([303.0, 297.0, 268.0]))}
        forcing0 = forcing0.copy(stl_am=jnp.asarray([303.0, 297.0, 268.0]))
        _, prog = self._term("prognostic")(state0, diag0, forcing0, terrain0)
        _, pres = term(state0, diag0, forcing0, terrain0)
        for name in ("cair", "csat", "water_stress_factor", "canopy_conductance"):
            np.testing.assert_array_equal(np.asarray(getattr(pres["surface"], name)),
                                          np.asarray(getattr(prog["surface"], name)), err_msg=name)
        # ... and with a prognostic skin the residual is the closed budget's G + melt + storage.
        sp = prog["surface"]
        np.testing.assert_allclose(
            sp.land_energy_residual,
            sp.ground_heat_flux + sp.snow_melt_heat_flux + sp.land_heat_storage, atol=1e-2)

    def test_an_unknown_mode_is_refused(self):
        with pytest.raises(ValueError, match="land_temperature"):
            self._term("fixed")

    def test_the_config_override_reaches_the_term(self):
        """The term-list override path (``physics.terms.<name>.land_params``)."""
        from jcm.runners import _build_term
        term = _build_term("tte_tke_vertical_diffusion", {
            "_target_": "jcm.physics.vertical_diffusion.tte_tke.vertical_diffusion."
                        "TteTkeVerticalDiffusion",
            "land_params": {"land_temperature": "prescribed"}})
        assert term.land_params.get_value().land_temperature == "prescribed"


class TestBulkSurfaceFluxes:
    """``surface_bulk``: the tile fluxes formed without the column's heat and moisture solve.

    A host that deposits the surface fluxes into its lowest layer instead of
    diffusing heat and moisture (the ``deposit_bulk`` modes of
    ``TteTkeVerticalDiffusion``) needs fluxes that do not come out of the
    column solve. These pin the two closures against the bulk formula written
    out by hand and against the coupled solve in the limit they stand for.
    """

    def _tiles(self, state, frac, c_h=(0.03, 0.01, 0.02)):
        return TestPerTileCoupling()._tiles(state, frac, c_h)

    def _hand_fluxes(self, state, params, tiles, implicit):
        rho = np.asarray(_surface_air_density(state))[:, None]
        k = DT * params.tpfac1 * rho * np.asarray(tiles.exchange_heat) / np.asarray(
            state.air_mass)[:, -1:]
        x_s = np.asarray(surface_heat_variable(tiles.temperature, tiles.saturation_humidity))
        q_s = np.asarray(tiles.saturation_humidity)
        x_a = np.asarray(heat_variable(state))[:, -1:]
        q_a = np.asarray(state.qv)[:, -1:]
        damp = 1.0 / (1.0 + k) if implicit else 1.0
        frac = np.asarray(tiles.fraction)
        ch = np.asarray(tiles.exchange_heat)
        sh = np.sum(frac * rho * c.cpd * ch * (x_s - x_a) * damp, axis=1)
        ev = np.sum(frac * rho * ch * (q_s - q_a) * damp, axis=1)
        return sh, ev

    def test_fluxes_are_the_bulk_formula_and_leave_the_column_alone(self):
        """Explicit: ``ρ·C·(X_s − X_K)`` on the step-start lowest level; implicit:
        the same over ``1 + k``. Neither puts the flux into the column: heat and
        moisture tendencies are those of the zero-flux bottom.
        """
        with float64():
            state = _make_marine_bl_state(ncol=2, sst_offset=4.0, wind=8.0)
            params = VDiffParameters.default()
            kk = uniform_conductances(state, 6.0)
            tiles = self._tiles(state, (0.6, 0.4, 0.0))
            closed, _, _ = vertical_diffusion_step(state, params, kk, DT)
            for mode in ("explicit", "implicit"):
                tend, fluxes, _ = vertical_diffusion_step(
                    state, params, kk, DT, surface_tiles=tiles, surface_bulk=mode)
                sh, ev = self._hand_fluxes(state, params, tiles, mode == "implicit")
                np.testing.assert_allclose(fluxes.sensible_heat, sh, rtol=1e-10)
                np.testing.assert_allclose(fluxes.evaporation, ev, rtol=1e-10)
                np.testing.assert_allclose(tend.temperature_tendency,
                                           closed.temperature_tendency, rtol=0, atol=0)
                np.testing.assert_allclose(tend.qv_tendency, closed.qv_tendency, rtol=0, atol=0)

    def test_implicit_is_the_coupled_solve_of_a_column_without_interior_exchange(self):
        """With no interior heat/moisture exchange the coupled solve deposits the
        whole flux in the lowest layer, which is what the implicit bulk closure
        assumes: fluxes and the land skin agree to round-off.
        """
        with float64():
            state = _land_column(ncol=2, land=0.5, water=0.3, ice=0.2)
            state, _, _ = _with_factors(state, w=0.6, h=0.7)
            params = VDiffParameters.default()
            still = uniform_conductances(state, 0.0)
            _, diag_c = vertical_diffusion_column(state, params, DT, land=_land_inputs(state))
            tiles = SurfaceTiles(
                fraction=state.surface_fraction, exchange_heat=diag_c.surface_exchange_heat,
                exchange_moisture=diag_c.surface_exchange_moisture,
                cair=state.surface_cair, csat=state.surface_csat,
                temperature=state.surface_temperature,
                saturation_humidity=_qsat(state.surface_temperature, state.pressure_half[:, -1:]),
                sublimation_fraction=state.surface_sublimation_fraction,
                land=_land_inputs(state))
            _, f_c, land_c = vertical_diffusion_step(state, params, still, DT, surface_tiles=tiles)
            _, f_b, land_b = vertical_diffusion_step(
                state, params, still, DT, surface_tiles=tiles, surface_bulk="implicit")
            for name in ("sensible_heat", "evaporation", "latent_heat"):
                np.testing.assert_allclose(getattr(f_b, name), getattr(f_c, name), rtol=1e-9)
            np.testing.assert_allclose(land_b.temperature, land_c.temperature, rtol=1e-11)
            assert np.all(np.abs(np.asarray(f_c.sensible_heat)) > 1.0)

    def test_column_entry_point_and_gradient(self):
        """``vertical_diffusion_column`` forwards the mode, returns finite fluxes
        of the coupled solve's sign, and they are differentiable in the lowest level.
        """
        with float64():
            state = _land_column(ncol=2, land=0.5, water=0.3, ice=0.2)
            state, _, _ = _with_factors(state, w=0.6, h=0.7)
            params = VDiffParameters.default()
            _, d_c = vertical_diffusion_column(state, params, DT, land=_land_inputs(state))
            for mode in ("explicit", "implicit"):
                _, d_b = vertical_diffusion_column(
                    state, params, DT, land=_land_inputs(state), surface_bulk=mode)
                for name in ("sensible_heat", "evaporation"):
                    got = np.asarray(getattr(d_b.surface_fluxes, name))
                    ref = np.asarray(getattr(d_c.surface_fluxes, name))
                    assert np.all(np.isfinite(got)) and np.all(np.sign(got) == np.sign(ref))

                def sensible(t_low, mode=mode):
                    s = state._replace(temperature=state.temperature.at[:, -1].set(t_low))
                    _, d = vertical_diffusion_column(
                        s, params, DT, land=_land_inputs(s), surface_bulk=mode)
                    return jnp.sum(d.surface_fluxes.sensible_heat)

                g = jax.grad(sensible)(state.temperature[:, -1])
                assert np.all(np.isfinite(np.asarray(g))) and np.all(np.asarray(g) < 0.0)

    def test_unknown_mode_is_refused(self):
        state = _make_marine_bl_state(ncol=1, sst_offset=4.0, wind=8.0)
        tiles = self._tiles(state, (1.0, 0.0, 0.0))
        with np.testing.assert_raises(ValueError):
            vertical_diffusion_step(state, VDiffParameters.default(),
                                    uniform_conductances(state, 6.0), DT,
                                    surface_tiles=tiles, surface_bulk="bulk")


def _assert_trees_identical(a, b, skip=()):
    """Every leaf of two pytrees bit-identical, except the leaves named in ``skip``."""
    leaves_a = jax.tree_util.tree_leaves_with_path(a)
    leaves_b = jax.tree_util.tree_leaves_with_path(b)
    assert [p for p, _ in leaves_a] == [p for p, _ in leaves_b]
    compared = 0
    for (path, x), (_, y) in zip(leaves_a, leaves_b):
        name = jax.tree_util.keystr(path)
        if any(s in name for s in skip):
            continue
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y), err_msg=name)
        compared += 1
    assert compared > 0


class TestDepositBulkDiffuse:
    """``deposit_source``: CAM5's order, the bulk fluxes deposited, then the column solve.

    The fluxes are those of ``surface_bulk="explicit"`` (the step-start lowest
    level); they enter the lowest layer as an explicit source before the
    zero-flux heat and moisture solve (CAM5 ``compute_vdiff`` with
    ``use_SPCAM=.false.``, ``diffusion_solver.F90`` l.640, 653-658, 736,
    770-773), and the dissipation heating of the momentum solve is kept.
    Tolerances: float64 throughout; the budgets sum ~24 layer increments of
    O(1e-2) K taken as differences of O(300) K values, so round-off reaches
    ~1e-13 relative per layer, and 1e-9 relative leaves a wide margin while
    still failing on any O(1e-6) leak (a ``tpfac2`` on the source, a wrong Δp
    or g, the moist heat capacity would each be 1e-4 to 1e-2).
    """

    @staticmethod
    def _column(name):
        """Return a warm-sea column, or a mixed land/water/ice column with JSBACH factors."""
        if name == "ocean":
            return _make_marine_bl_state(ncol=2, sst_offset=4.0, wind=8.0), False
        state = _land_column(ncol=2, land=0.7, water=0.2, ice=0.1)
        return _with_factors(state, w=0.6, h=0.7)[0], True

    def _run(self, name, deposit_source):
        state, has_land = self._column(name)
        land = _land_inputs(state) if has_land else None
        params = VDiffParameters.default()
        tend, diag = vertical_diffusion_column(
            state, params, DT, land=land, surface_bulk="explicit",
            deposit_source=deposit_source)
        return state, tend, diag

    @pytest.mark.parametrize("name", ["ocean", "land"])
    def test_the_column_receives_exactly_the_surface_fluxes_and_the_dissipation(self, name):
        """∫q̇ dp/g = E and c_pd·∫Ṫ dp/g = SHF + dissipation, to round-off."""
        with float64():
            state, tend, diag = self._run(name, True)
            dm = np.asarray(state.air_mass)
            fluxes = diag.surface_fluxes
            moisture = np.sum(dm * np.asarray(tend.qv_tendency), axis=1)
            heating = np.sum(dm * c.cpd * np.asarray(tend.temperature_tendency), axis=1)
            np.testing.assert_allclose(moisture, fluxes.evaporation, rtol=1e-9)
            np.testing.assert_allclose(
                heating, fluxes.sensible_heat + diag.kinetic_energy_dissipation, rtol=1e-9)
            # the dry static energy change alone is the sensible heat flux
            np.testing.assert_allclose(np.sum(tend.heating_rate, axis=1),
                                       fluxes.sensible_heat, rtol=1e-9)
            assert np.all(np.abs(np.asarray(fluxes.sensible_heat)) > 10.0)
            assert np.all(np.asarray(diag.kinetic_energy_dissipation) > 0.0)

    @pytest.mark.parametrize("name", ["ocean", "land"])
    def test_everything_but_heat_and_vapour_is_the_deposit_bulk_step(self, name):
        """Fluxes, land skin, stresses, momentum, qc/qi, TKE and every diagnostic: bit-identical."""
        with float64():
            _, t_b, d_b = self._run(name, False)
            _, t_d, d_d = self._run(name, True)
            _assert_trees_identical(
                t_b, t_d, skip=("temperature_tendency", "qv_tendency", "heating_rate"))
            _assert_trees_identical(d_b, d_d)
            if name == "land":
                assert d_d.land_balance is not None

    def test_without_interior_exchange_it_is_the_deposit_plus_dissipation(self):
        """Zero interior heat/moisture conductance: the lowest layer takes
        ``SHF·g/(c_pd·Δp)`` and ``E·g/Δp`` (the deposit-only tendencies, with
        the model's g) plus the dissipation heating, and no other layer moves.
        """
        with float64():
            state = _make_marine_bl_state(ncol=2, sst_offset=4.0, wind=8.0)
            params = VDiffParameters.default()
            still = uniform_conductances(state, 0.0)
            tiles = TestPerTileCoupling()._tiles(state, (0.6, 0.4, 0.0))
            c_m = jnp.full((2,), 0.02)
            zero = jnp.zeros(2)
            tend, fluxes, _ = vertical_diffusion_step(
                state, params, still, DT, surface_momentum=(c_m, zero, zero),
                surface_tiles=tiles, surface_bulk="explicit", deposit_source=True)
            dp = np.asarray(state.pressure_half[:, -1] - state.pressure_half[:, -2])
            ke = _kinetic_energy_loss(state, tend)
            assert np.all(ke[:, -1] > 0.0) and np.all(ke[:, :-1] == 0.0)
            want_t = np.zeros_like(ke)
            want_t[:, -1] = (np.asarray(fluxes.sensible_heat) * c.grav / (c.cpd * dp)
                             + ke[:, -1] / (c.cpd * DT))
            want_q = np.zeros_like(ke)
            want_q[:, -1] = np.asarray(fluxes.evaporation) * c.grav / dp
            np.testing.assert_allclose(tend.temperature_tendency, want_t, rtol=1e-9, atol=1e-15)
            np.testing.assert_allclose(tend.qv_tendency, want_q, rtol=1e-9, atol=1e-18)

    def test_the_fluxes_do_not_see_the_column_and_the_tendencies_differentiate(self):
        """∂(fluxes)/∂(T, q) above the lowest level is exactly zero; the summed
        tendencies of the column have finite gradients, and those of the step
        at given conductances (the deposit and the solve, without the
        closure's kinks) agree with a central difference.
        """
        with float64():
            base = _with_factors(_land_column(ncol=2, land=0.7, water=0.2, ice=0.1),
                                 w=0.6, h=0.7)[0]
            params = VDiffParameters.default()

            def run(t, q):
                s = base._replace(temperature=t, qv=q)
                return vertical_diffusion_column(
                    s, params, DT, land=_land_inputs(s), surface_bulk="explicit",
                    deposit_source=True)

            def fluxes(t, q):
                f = run(t, q)[1].surface_fluxes
                return jnp.sum(f.sensible_heat) + c.alhc * jnp.sum(f.evaporation)

            g_t, g_q = jax.grad(fluxes, argnums=(0, 1))(base.temperature, base.qv)
            np.testing.assert_array_equal(np.asarray(g_t)[:, :-1], 0.0)
            np.testing.assert_array_equal(np.asarray(g_q)[:, :-1], 0.0)
            assert np.all(np.asarray(g_t)[:, -1] < 0.0)

            def tendencies(t, q):
                tend = run(t, q)[0]
                return jnp.sum(tend.temperature_tendency) + 1e3 * jnp.sum(tend.qv_tendency)

            g_t, g_q = jax.grad(tendencies, argnums=(0, 1))(base.temperature, base.qv)
            assert np.all(np.isfinite(np.asarray(g_t))) and np.all(np.isfinite(np.asarray(g_q)))

            ocean = _make_marine_bl_state(ncol=2, sst_offset=4.0, wind=8.0)
            tiles = TestPerTileCoupling()._tiles(ocean, (0.6, 0.4, 0.0))
            kk = uniform_conductances(ocean, 6.0)
            c_m, zero = jnp.full((2,), 0.02), jnp.zeros(2)

            def step(t, q, u):
                s = ocean._replace(temperature=t, qv=q, u=u)
                tend, _, _ = vertical_diffusion_step(
                    s, params, kk, DT, surface_momentum=(c_m, zero, zero),
                    surface_tiles=tiles, surface_bulk="explicit", deposit_source=True)
                return tend.temperature_tendency, tend.qv_tendency

            check_gradients(step, (ocean.temperature, ocean.qv, ocean.u), rtol=1e-4)

    def test_the_deposit_is_mixed_upward_within_the_step(self):
        """A warm, moist surface under a well-mixed layer: the deposit warms and
        moistens several layers in one step, and the lowest layer less than the
        deposit alone would, where the deposit-only convention touches only it.
        """
        with float64():
            state, tend, diag = self._run("ocean", True)
            dp = np.asarray(state.pressure_half[:, -1] - state.pressure_half[:, -2])
            deposit_t = np.asarray(diag.surface_fluxes.sensible_heat) * c.grav / (c.cpd * dp)
            deposit_q = np.asarray(diag.surface_fluxes.evaporation) * c.grav / dp
            dt_prof = np.asarray(tend.temperature_tendency)
            dq_prof = np.asarray(tend.qv_tendency)
            assert np.all(deposit_t > 0.0) and np.all(deposit_q > 0.0)
            assert np.all(dt_prof[:, -1] < deposit_t) and np.all(dq_prof[:, -1] < deposit_q)
            assert np.all(np.sum(dt_prof[:, :-1] > 0.1 * dt_prof[:, -1:], axis=1) >= 3)
            assert np.all(np.sum(dq_prof[:, :-1] > 0.1 * dq_prof[:, -1:], axis=1) >= 3)

    def test_the_source_needs_bulk_fluxes(self):
        state = _make_marine_bl_state(ncol=1, sst_offset=4.0, wind=8.0)
        tiles = TestPerTileCoupling()._tiles(state, (1.0, 0.0, 0.0))
        kk = uniform_conductances(state, 6.0)
        params = VDiffParameters.default()
        with pytest.raises(ValueError, match="deposit_source"):
            vertical_diffusion_step(state, params, kk, DT, surface_tiles=tiles,
                                    deposit_source=True)
        with pytest.raises(ValueError, match="deposit_source"):
            vertical_diffusion_step(state, params, kk, DT, surface_bulk="explicit",
                                    deposit_source=True)


class TestDepositBulkDiffuseTerm:
    """``prescribed_tphysac_mode="deposit_bulk_diffuse"`` on the term."""

    def _outputs(self, mode):
        from .vertical_diffusion import TteTkeVerticalDiffusion
        term = TteTkeVerticalDiffusion(prescribed_tphysac_mode=mode)
        return term(*TestTerm()._inputs(TestTerm.COLUMNS))

    def test_only_heat_and_vapour_differ_from_deposit_bulk(self):
        """Same surface fields, momentum, qc/qi and TKE as ``deposit_bulk``; the
        heat and vapour are deposited and mixed: the column receives the
        published fluxes (float32 term), and the layers above the lowest move.
        """
        tend_b, out_b = self._outputs("deposit_bulk")
        tend_d, out_d = self._outputs("deposit_bulk_diffuse")
        # PhysicsTendency's leaves carry no names, so its fields are compared by name.
        for field in ("u_wind", "v_wind"):
            np.testing.assert_array_equal(np.asarray(getattr(tend_b, field)),
                                          np.asarray(getattr(tend_d, field)), err_msg=field)
        _assert_trees_identical(tend_b.tracers, tend_d.tracers)
        _assert_trees_identical(out_b["surface"], out_d["surface"])
        # The carried vertical-diffusion fields by name: only the same-step
        # humidity tendency it republishes for the convection may differ.
        vd_b, vd_d = out_b["vertical_diffusion"], out_d["vertical_diffusion"]
        names = [f.name for f in dataclasses.fields(vd_b) if f.name != "qv_tendency"]
        assert len(names) > 10
        for field in names:
            _assert_trees_identical(getattr(vd_b, field), getattr(vd_d, field))
        assert not np.array_equal(np.asarray(vd_b.qv_tendency), np.asarray(vd_d.qv_tendency))
        # deposit_bulk touches only the lowest layer; the new mode mixes upward
        assert np.all(np.asarray(tend_b.temperature)[:-1] == 0.0)
        assert np.any(np.asarray(tend_d.temperature)[:-1] != 0.0)
        assert np.any(np.asarray(tend_d.specific_humidity)[:-1] != 0.0)

    def test_the_mode_is_validated(self):
        from .vertical_diffusion import TteTkeVerticalDiffusion
        with pytest.raises(ValueError, match="couple_surface"):
            TteTkeVerticalDiffusion(prescribed_tphysac_mode="deposit_bulk_diffuse",
                                    couple_surface=False)
        with pytest.raises(ValueError, match="takes no"):
            TteTkeVerticalDiffusion(prescribed_tphysac_mode="deposit_bulk_diffuse",
                                    prescribed_tphysac="some_file.nc")
        term = TteTkeVerticalDiffusion(prescribed_tphysac_mode="deposit_bulk_diffuse")
        assert term._surface_bulk == "explicit" and term._deposit_source
        assert not TteTkeVerticalDiffusion(prescribed_tphysac_mode="deposit_bulk")._deposit_source


class TestSkipUnusedHeatMoistureSolve:
    """The bulk-deposit modes never use the column's heat and humidity solution,
    so by default the two systems are not built (``skip_heat_moisture``). Leaving
    them out must change nothing that is used.
    """

    @pytest.mark.parametrize("mode", ["deposit_bulk", "deposit_bulk_implicit"])
    def test_the_term_output_is_identical_with_and_without_the_two_solves(self, mode):
        from .vertical_diffusion import TteTkeVerticalDiffusion
        inputs = TestTerm()._inputs(TestTerm.COLUMNS)
        skipped = TteTkeVerticalDiffusion(prescribed_tphysac_mode=mode)
        solved = TteTkeVerticalDiffusion(prescribed_tphysac_mode=mode,
                                         skip_unused_heat_moisture_solve=False)
        assert skipped._skip_heat_moisture and not solved._skip_heat_moisture
        tend_s, out_s = skipped(*inputs)
        tend_f, out_f = solved(*inputs)
        # PhysicsTendency's leaves carry no names, so its fields are compared by name.
        for field in ("u_wind", "v_wind", "temperature", "specific_humidity"):
            np.testing.assert_array_equal(np.asarray(getattr(tend_s, field)),
                                          np.asarray(getattr(tend_f, field)), err_msg=field)
        _assert_trees_identical(tend_s.tracers, tend_f.tracers)
        _assert_trees_identical(out_s["surface"], out_f["surface"])
        vd_s, vd_f = out_s["vertical_diffusion"], out_f["vertical_diffusion"]
        for field in dataclasses.fields(vd_s):
            _assert_trees_identical(getattr(vd_s, field.name), getattr(vd_f, field.name))

    def test_the_step_returns_zero_heat_and_humidity_tendencies(self):
        """At the step level the skipped systems give exact zeros, and every other
        output is that of the full solve.
        """
        state = _make_marine_bl_state(ncol=2, sst_offset=4.0, wind=8.0)
        tiles = TestPerTileCoupling()._tiles(state, (1.0, 0.0, 0.0))
        kk = uniform_conductances(state, 6.0)
        params = VDiffParameters.default()
        zero = jnp.zeros(2)
        c_m = jnp.full(2, 1.5e-3 * 8.0)
        kw = dict(surface_momentum=(c_m, zero, zero), surface_tiles=tiles,
                  surface_bulk="explicit")
        full = vertical_diffusion_step(state, params, kk, DT, **kw)
        skip = vertical_diffusion_step(state, params, kk, DT, skip_heat_moisture=True, **kw)
        for name in ("temperature_tendency", "qv_tendency", "heating_rate"):
            assert np.all(np.asarray(getattr(skip[0], name)) == 0.0), name
            assert np.any(np.asarray(getattr(full[0], name)) != 0.0), name
        zeroed = dict(temperature_tendency=skip[0].temperature_tendency,
                      qv_tendency=skip[0].qv_tendency, heating_rate=skip[0].heating_rate)
        _assert_trees_identical(full[0]._replace(**zeroed), skip[0])
        _assert_trees_identical(full[1], skip[1])
        assert full[2] is None and skip[2] is None      # an ocean column: no land balance

    def test_the_skip_needs_bulk_fluxes_without_the_source(self):
        state = _make_marine_bl_state(ncol=1, sst_offset=4.0, wind=8.0)
        tiles = TestPerTileCoupling()._tiles(state, (1.0, 0.0, 0.0))
        kk = uniform_conductances(state, 6.0)
        params = VDiffParameters.default()
        with pytest.raises(ValueError, match="skip_heat_moisture"):
            vertical_diffusion_step(state, params, kk, DT, surface_tiles=tiles,
                                    skip_heat_moisture=True)
        with pytest.raises(ValueError, match="skip_heat_moisture"):
            vertical_diffusion_step(state, params, kk, DT, surface_tiles=tiles,
                                    surface_bulk="explicit", deposit_source=True,
                                    skip_heat_moisture=True)


class TestDepositEnergyConsistent:
    """``deposit_energy_consistent=True``: the bulk deposit keeps the heating by
    the kinetic energy the momentum mixing removes and uses the gravity of the
    model's mass, so the column receives the surface fluxes plus that heating.
    """

    def _pair(self, mode="deposit_bulk"):
        from .vertical_diffusion import TteTkeVerticalDiffusion
        inputs = TestTerm()._inputs(TestTerm.COLUMNS)
        plain = TteTkeVerticalDiffusion(prescribed_tphysac_mode=mode)(*inputs)
        fixed = TteTkeVerticalDiffusion(prescribed_tphysac_mode=mode,
                                        deposit_energy_consistent=True)(*inputs)
        return inputs, plain, fixed

    @pytest.mark.parametrize("mode", ["deposit_bulk", "deposit_bulk_implicit"])
    def test_only_temperature_and_the_lowest_humidity_change(self, mode):
        _, (tend_p, out_p), (tend_f, out_f) = self._pair(mode)
        for field in ("u_wind", "v_wind"):
            np.testing.assert_array_equal(np.asarray(getattr(tend_p, field)),
                                          np.asarray(getattr(tend_f, field)), err_msg=field)
        _assert_trees_identical(tend_p.tracers, tend_f.tracers)
        _assert_trees_identical(out_p["surface"], out_f["surface"])
        t_p, t_f = np.asarray(tend_p.temperature), np.asarray(tend_f.temperature)
        q_p, q_f = np.asarray(tend_p.specific_humidity), np.asarray(tend_f.specific_humidity)
        # the plain deposit touches only the lowest layer; the heating is added above it too
        assert np.all(t_p[:-1] == 0.0) and np.any(t_f[:-1] != 0.0)
        # humidity: the same deposit, but for the gravity of the model's mass
        assert np.all(q_f[:-1] == 0.0)
        np.testing.assert_allclose(q_f[-1], q_p[-1] * c.grav / 9.80665, rtol=2e-6)

    def test_the_heating_is_the_kinetic_energy_the_momentum_mixing_removes(self):
        """Layer by layer, c_pd dT/dt plus the change of kinetic energy of the step
        is zero: the heating returns exactly the kinetic energy the momentum
        solve takes out (float64, relative tolerance 1e-10 of the largest term).
        """
        with float64():
            state = _make_marine_bl_state(ncol=2, sst_offset=4.0, wind=8.0)
            tiles = TestPerTileCoupling()._tiles(state, (1.0, 0.0, 0.0))
            kk = uniform_conductances(state, 6.0)
            params = VDiffParameters.default()
            zero = jnp.zeros(2)
            c_m = jnp.full(2, 1.5e-3 * 8.0)
            tend, _, _ = vertical_diffusion_step(
                state, params, kk, DT, surface_momentum=(c_m, zero, zero), surface_tiles=tiles,
                surface_bulk="explicit", skip_heat_moisture=True, dissipation_heating=True)
            u_new = np.asarray(state.u + DT * tend.u_tendency)
            v_new = np.asarray(state.v + DT * tend.v_tendency)
            ke_change = 0.5 * (u_new ** 2 + v_new ** 2 - np.asarray(state.u) ** 2 - np.asarray(state.v) ** 2)
            heat = c.cpd * DT * np.asarray(tend.temperature_tendency)
            assert np.max(np.abs(ke_change)) > 1e-3                  # the momentum did mix
            np.testing.assert_allclose(heat, -ke_change, rtol=0, atol=1e-10 * np.max(np.abs(ke_change)))
            # the column as a whole loses kinetic energy (surface drag and mixing), so it is heated
            assert np.all(np.sum(heat * np.asarray(state.air_mass), axis=1) > 0.0)
            assert np.all(np.asarray(tend.qv_tendency) == 0.0)

    def test_it_is_refused_where_it_has_no_meaning(self):
        from .vertical_diffusion import TteTkeVerticalDiffusion
        for kw in (dict(prescribed_tphysac_mode="flux"),
                   dict(prescribed_tphysac_mode="deposit_own"),
                   dict(prescribed_tphysac_mode="deposit_bulk_diffuse"),
                   dict(prescribed_tphysac_mode="deposit_bulk", skip_unused_heat_moisture_solve=False)):
            with pytest.raises(ValueError, match="deposit_energy_consistent"):
                TteTkeVerticalDiffusion(deposit_energy_consistent=True, **kw)

"""ResCu + NN-cloud as a composable jcm PhysicsTerm.

Faithful re-implementation of the deployed HyCAM coupling
(``HyCAM-ftorch``: ``ResNet_BN_module_fixer.f90`` + the modified
``physpkg.F90``/``radiation.F90`` of CESM1.1 CAM5) inside the jcm
ECHAM-stack host. One term runs, per step and column:

1. the SUPER net (ResNetSuper 32->4: dq_crm, SPDT, Qc, Qi) on the seq2
   input stack [t-2 block | t-1 block | t0 block], memory fed with the
   net's own previous (post-rectifier) outputs;
2. the deployed procedural rectifiers, in the deployed order: DSE-CFL
   heating clip, moisture CFL + saturation-deficit clip, negative-
   moisture floor (without latent-heat compensation — disabled in the
   deployed code too), condensate positivity, then sequentially the
   supersaturation ``correct_RH`` relaxation and the ``ne_precip``
   negative-precip fixer (both applied to the internally-updated state,
   mirroring CAM's sequential physics_update calls);
3. the CLOUD net (4->6: SPNC, SPNI, SPQS, SPNS, CLOUD, CLDFSNOW) on the
   super net's outputs, with the deployed gating/clamps, and the
   M2005 effective radii — published to radiation via ``CloudData``.

Variable/unit contract (established against training + Fortran; see
jcm_rescu/rescu_port/PORT_SPEC.md):

- Columns are TOP-FIRST over exactly 30 levels — the jcm physics
  internal frame on the CAM5 L30 grid, so no flip and no remap.
- jcm physics humidity/tracers are NUMERICALLY kg/kg — the state
  bridge's gram/kilogram dimensionalize (and the g/kg units attrs) are
  metadata only; every native consumer (Tiedtke, TTE-TKE, the RRTMGP
  condensate path with its 1e-2 in-cloud cap) treats the values as
  kg/kg. The net also works in kg/kg, so NO scaling anywhere. (A /1000
  here caused the 2026-09-04 smoke blow-up: the net saw a bone-dry
  world while its tendencies were applied 1000x too strong.)
- ``divq_ls``/``divt_ls`` = (state_now - state_after_last_ResCu)/dt,
  anchored by the carry's ``q_hist``/``t_hist`` — the whole non-moist-
  physics one-step difference (dynamics + radiation + vertical
  diffusion + GWD), exactly the HyCAM/SPCAM training definition. This
  requires the term to run FIRST among the tendency terms of the step
  (before radiation/vdiff), which also mirrors CAM's tphysbc ordering.
- FLUXQ = lhf/2.501e6 and FLUXT = shf/1004.64 from the previous step's
  TTE-TKE delivered surface fluxes (positive up, same sign as CAM's
  cam_in; the one-step lag matches cam_in's coupler provenance).
- SOLIN is computed same-step from solar geometry (mirrors HyCAM's
  bespoke ``get_insolation``); LWUP comes from the radiation carry's
  ``surface_lw_up`` (one step lagged, like ``cam_in%lwup``).
- Qc/Qi (and the qc/qi tracers) are STATES: the tracer tendencies are
  set to land the post-step tracers exactly on the NN outputs — the
  jcm operator-split equivalent of HyCAM's CLDLIQ/CLDICE overwrite.
- Surface precip = column integral of the (rectified) dq_crm on the
  active levels; snow is the deployed hard switch (near-surface
  T <= 273.15 K -> all snow). The 2 m reference temperature CAM uses
  is approximated by the lowest-model-level temperature (documented
  deviation; jcm's surface data does not publish t2m).
- Snow is NOT radiatively active here: jcm's cloud optics has no snow
  category, so SPQS/SPNS/CLDFSNOW have no radiative consumer (decision
  2026-09-06: with no snow-optics pathway in the host, do not force
  snow into radiation by folding it into the ice category). The
  deployed HyCAM host (CAM5) does radiate snow via CLDFSNOW/qs, and
  ablating it there is worth LWCF -8 / SWCF +9.4 W/m² — so this port
  is the nosnowrad analog until a real snow-optics category (snow
  water path + re_snow through the ice LUT, CAM5-style) exists. The
  NN's qs/ns are still computed with the deployed clips (diagnostics
  and future consumers), and surface precip snow partitioning is
  unaffected.

Cold start: HyCAM seeds the two memory slots with 2 steps of real CAM
physics before coupling (begincouple=3). This host has no conventional
moist physics, so the first ``seed_steps`` calls record zero-tendency
persistence blocks (real state/forcings, dq_crm=SPDT=0, Qc/Qi from the
tracers) and apply no tendency; the net fires from call seed_steps on.
A checkpoint resume restores the carry, so no restart shock (the
HyCAM restart-guard semantics come for free).
"""

from __future__ import annotations

from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax_solar import direct_solar_irradiance

from jcm.forcing import ForcingData
from jcm.physics.clouds.cloud_data import CloudData
from jcm.physics.convection.rescu import fixers
from jcm.physics.convection.rescu.cam_saturation import (
    CP,
    GRAVIT,
    HLATV,
)
from jcm.physics.convection.rescu.effective_radius import m2005_effradius
from jcm.physics.convection.rescu.network import (
    denormalize,
    load_npz_params,
    n_res_blocks,
    normalize,
    resnet1d_apply,
    resnet1d_apply_qcqi_branch,
)
from jcm.physics.convection.rescu.types import ResCuData, ResCuMemoryBlock
from jcm.physics.coords_util import column_lat_lon
from jcm.physics.physics_term import PhysicsTerm, TracerSpec
from jcm.physics.radiation import current_cos_zenith
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.terrain import TerrainData

# The nets are fixed to the 30 CAM5 levels. On an extended grid (e.g.
# L38 = CAM5 L30 + the L47 mesospheric top, get_echam_levels(38)) they
# act on the BOTTOM 30 model layers (top-first index ext..nlev-1); the
# extension layers get zero NN tendency and zero cloud.
_NN_LEVS = 30

# Fortran 1-based level bounds of the deployed coupling (pver=30),
# expressed 0-based top-first. The NN moisture/cloud-water outputs act
# on levels 7..pver (idx 6..29); the CFL clips stop 8 levels above the
# surface (heating additionally starts one level lower).
_QV_TOP = 6         # first active level for dq_crm / Qc / floor (Fortran 7)
_HEAT_CLIP_TOP = 7  # Fortran 8
_CLIP_BOTTOM_OFFSET = 8  # clips end at pver-8 (Fortran), inclusive


def _tree_where(cond, a, b):
    """Element-wise ``where`` over two identical pytrees (scalar cond)."""
    return jax.tree_util.tree_map(lambda x, y: jnp.where(cond, x, y), a, b)


class ResCuConvection(PhysicsTerm):
    """ResCu convection emulator + NN-cloud + HyCAM rectifiers."""

    name: ClassVar[str] = "rescu_convection"
    category: ClassVar[str] = "convection"
    # pressure_full/pressure_half come from MoistAirColumnState upstream.
    # radiation / vertical_diffusion / surface are read via .get() from
    # the CARRY (previous step — the cam_in lag), deliberately not listed
    # (the TteTke own-carry precedent).
    requires: ClassVar[tuple[str, ...]] = ("pressure_full", "pressure_half")
    provides: ClassVar[tuple[str, ...]] = ("clouds", "rescu")
    carry_slots: ClassVar[dict[str, type]] = {
        "clouds": CloudData,
        "rescu": ResCuData,
    }

    def __init__(
        self,
        super_weights: str,
        cloud_weights: str,
        norms: str,
        solar_constant: float = 1361.0,
        seed_steps: int = 2,
        rh_tau: float = 86400.0,
        rectifiers: bool = True,
        rh_corrector: bool = False,
        seed_physics: str = "persistence",
        smooth_forcings: bool = False,
        consistent_forcing: bool = False,
        radii: str = "m2005",
        vertical_remap: str = "window",
        prescribed_tphysac: str | None = None,
        cloud_outputs_stop_grad: bool = False,
        heat_top_mask: bool = False,
        qcqi_branch_weights: str | None = None,
        cloud_qv_input: bool = False,
        active_top_level: int | None = None,
        frozen_condensate_super: str | None = None,
        frozen_condensate_branch: str | None = None,
        condensate_phase_by_t: float | None = None,
        condensate_phase_detach_t: bool = False,
        cloud_net_detach: bool = False,
        condensate_input_detach: bool = False,
        cloud_net: str = "nn",
    ):
        """Load the exported nets and normalization constants.

        Args:
            super_weights: ``.npz`` export of the super-net state_dict
                (rescu_port/export_weights.py; parity-checked vs the
                deployed TorchScript ``weights411/rescu_super.pt``).
            cloud_weights: same for the cloud net
                (``rescufixer/rescu_cloud.pt``).
            norms: ``.npz`` with the per-channel min/max in the deployed
                channel order (verified equal to the run-dir
                ``inout_1.nc`` arrays, which are level-constant).
            solar_constant: total solar irradiance for the SOLIN input
                (HyCAM's band sum is ~1360.9; jcm radiation default 1361).
            seed_steps: cold-start calls that record memory without
                firing the net (HyCAM: 2).
            rh_tau: supersaturation relaxation timescale [s].
            rectifiers: apply the deployed post-NN fixer chain (CFL
                clips, correct_RH, ne_precip). False = raw NN tendencies
                (diagnostic mode; the negative-moisture floor stays).
            rh_corrector: with rectifiers=False, still apply the
                correct_RH supersaturation relaxation (tau = rh_tau) to the
                raw tendencies; no CFL clips, no ne_precip (2026-11-03).
            seed_physics: what drives the first ``seed_steps`` calls.
                ``"persistence"`` (deployed port behaviour): zero moist
                tendency, memory seeded with dq_crm=SPDT=0 — an input
                pattern the nets never saw in training (HyCAM's
                restart-shock failure mode). ``"tiedtke"``: run
                Tiedtke-Nordeng convection during the seed steps, apply
                its tendencies, and record its REAL dq/dT into the seq2
                memory — the analog of HyCAM's begincouple prelude,
                where 2 steps of conventional CAM physics seed the
                memory before the NN takes over.
            smooth_forcings: apply two horizontal 1-2-1 passes to the
                divq/divt forcing inputs — returns them
                to the training host's FV-smooth distribution; breaks
                the moisture-channel lattice feedback diagnostically.
            consistent_forcing (2026-09-24): anchor the divq/divt
                reconstruction on the tendency the dycore ACTUALLY
                applies. The dycore projects the composed physics tendency
                onto the T63 spectral basis before adding it, but the
                deployed anchor (``q3``/``t3``) is the un-projected post-NN
                state, so the truncation residual of the NN's own sharp
                tendency (23-28 % of dq rms at 850 hPa in the tropics,
                5-day means) re-enters next step as spurious "advection"
                and self-amplifies (the lattice feedback smooth_forcings
                was patched in for). With this on, the anchor is
                ``q_now + dt * P(dq_applied)`` where ``P`` = to_nodal
                (to_modal(.)), so the residual cancels and the forcing
                is the dynamics increment + the projected other physics
                (the CAM definition, minus the artifact). Needs the
                vectorized nodal geometry (like smooth_forcings).
            radii: ``"m2005"`` (deployed) publishes the M2005 radii from
                the NN's SPNC/SPNI; ``"host1m"`` publishes none, so
                radiation falls back to the host's 1-moment diagnostics
                and the NN-cloud contributes only CLOUD + condensate.
            vertical_remap: how the model column meets the nets' 30 CAM5
                levels. ``"window"`` (deployed): the bottom 30 model
                layers must BE the CAM5 table (L30 / L38 grids), no
                interpolation. ``"cam5"`` (2026-09-19): run on ANY hybrid
                grid (e.g. the native ECHAM T63L47) — inputs are
                interpolated linearly in ln(p) from the model levels onto
                the CAM5 column built from each column's surface pressure
                and the CAM5 hybrid table, the nets + rectifiers run
                there, and tendencies / cloud fields are interpolated
                back (zero above the CAM5 lid). The seq2 memory stays in
                the 30-level NN frame either way.

        """
        # HyCAM "cloud retrain" configuration (ported from jax-gcm-sso 2026-10-25; user: use the +q NN-cloud of the HyCAM revision
        # for the clean-protocol training): qcqi_branch_weights = the Qc/Qi branch (block-10 copy + conv2 rows 2-3,
        # rescu_port/weights_cloudretrain/qcqi_branch.npz) replacing ResCu's Qc/Qi rows; cloud_qv_input = the 5-input NN-cloud
        # (QL, TL, Qc, Qi, SPPS; nn_cloud_qv_ep68.npz with norms rescu_norms_cloudretrain.npz). Both default off = published port.
        nets = {"super": load_npz_params(super_weights), "cloud": load_npz_params(cloud_weights)}
        if qcqi_branch_weights: nets["qcqi_branch"] = load_npz_params(qcqi_branch_weights)
        self.net_params = nnx.Param(nets)
        self._qcqi_branch = bool(qcqi_branch_weights); self._cloud_qv_input = bool(cloud_qv_input)
        self._n_blocks_super = n_res_blocks(self.net_params.get_value()["super"])
        self._n_blocks_cloud = n_res_blocks(self.net_params.get_value()["cloud"])
        with np.load(norms) as d:
            self._norms = nnx.Variable({k: jnp.asarray(d[k]) for k in d.files})
        self._solar_constant = float(solar_constant)
        self._seed_steps = int(seed_steps)
        self._rh_tau = float(rh_tau)
        self._rectifiers = bool(rectifiers)
        self._rh_corrector = bool(rh_corrector)   # 2026-11-03 (user: 'activate the RH corrector'): correct_RH alone when rectifiers=False
        # 2026-10-25 online-training fixes (default off = deployed behaviour). cloud_outputs_stop_grad: the super net's qc/qi
        # outputs get no gradient (with the host microphysics inactive and radiation under stop-grad they reach the loss only
        # through the net's own memory inputs and collapsed cloud ice to zero in stage 1). heat_top_mask: zero the dT output
        # above the first active level of dq/qc (_QV_TOP = 72 hPa on the CAM5 L30 column), where dq and qc are already zero
        # and the trained nets drifted to +-4 K/day with no loss term covering those levels.
        self._cloud_outputs_stop_grad = bool(cloud_outputs_stop_grad)
        self._heat_top_mask = bool(heat_top_mask)
        # 2026-10-29 (user: 'set a T threshold for the gradient to fix qc and qi, the qi is moved to qc'): condensate_phase_by_t = T_ice [K].
        # The net's qc + qi rows give only the TOTAL condensate; the phase is set by temperature (all ice at T <= T_ice, all liquid at
        # T >= 273.15 K, linear between; ECHAM cthomi = 238.15 K), so the gradient can change how much condensate there is but never
        # trade ice for liquid. None = deployed behaviour (net rows used as qc and qi; ice only zeroed above 0 C).
        self._phase_t_ice = float(condensate_phase_by_t) if condensate_phase_by_t is not None else None
        # 2026-10-29 (r2 diagnosis): with the partition live, 2-day gradients exploded to 1e9..1e11 while 4-step (one radiation
        # call) gradients equalled the no-partition ones, i.e. the adjoint amplifies through the T -> ice fraction -> radiation
        # -> T loop over the 24 radiation calls. condensate_phase_detach_t=true evaluates the ice fraction from a detached
        # temperature: the forward model is unchanged, the net still gets the gradient of the total condensate, the phase
        # switch itself carries none.
        self._phase_detach_t = bool(condensate_phase_detach_t)
        # 2026-10-30 (user: 'freeze the NN-cloud, train ResCu with the T threshold'): cloud_net_detach=true makes the NN-cloud a
        # frozen diagnostic for the gradient: its outputs (nc, ni, qs, ns, cloud fraction) are detached, so no gradient reaches its
        # weights and none flows from the condensate through the cloud net into the radii / radiation. Forward unchanged.
        self._cloud_net_detach = bool(cloud_net_detach)
        # 2026-10-30: the condensate tracers (last step's net output) re-enter the super net through the seq2 memory block; with
        # ice now present the step-to-step loop condensate -> net -> condensate amplifies the adjoint (~1e6 at 2 days even with
        # the radiation gradient cut). condensate_input_detach=true detaches qc/qi at that INPUT only; the tendency
        # (qc_sp - qc_tr)/dt and everything else keep their gradient. Forward unchanged.
        self._condensate_input_detach = bool(condensate_input_detach)
        # 2026-10-25 (user: nothing above 100 hPa in the loss, so nothing above it from the net either): active_top_level = first active
        # NN level (top-first, CAM5 L30 frame) for dq / qc / precip / the dT mask; None = the deployed _QV_TOP (6 = 72 hPa); 8 = 103 hPa.
        self._active_top = int(active_top_level) if active_top_level is not None else _QV_TOP
        # 2026-10-26 FROZEN CONDENSATE: with cloud_outputs_stop_grad the condensate head keeps its weights but the shared trunk drifts, and
        # in one epoch of 1-day training the cloud ice grew 20x (ice up to 20 hPa, +18 K). frozen_condensate_super (+ _branch for the +q
        # configuration) = npz of the UNTRAINED nets kept in an nnx.Variable (never trained); qc/qi are taken from a second forward pass of
        # that copy on the same inputs, dq/dT from the trained net. Default None = deployed behaviour.
        fz = {}
        if frozen_condensate_super: fz["super"] = {k: jnp.asarray(v) for k, v in load_npz_params(frozen_condensate_super).items()}
        if frozen_condensate_branch: fz["qcqi_branch"] = {k: jnp.asarray(v) for k, v in load_npz_params(frozen_condensate_branch).items()}
        self.frozen_params = nnx.Variable(fz) if fz else None
        self._frozen_condensate = bool(frozen_condensate_super)
        self._smooth_forcings = bool(smooth_forcings)
        self._consistent_forcing = bool(consistent_forcing)
        if radii not in ("m2005", "host1m"):
            raise ValueError(f"unknown radii mode {radii!r}")
        self._publish_radii = radii == "m2005"
        # 2026-10-30 (user: 'remove the NN-cloud, use conventional cloud fraction diagnose'): cloud_net="none" skips the NN-cloud
        # entirely. The published cloud fraction, numbers and snow are zero, so the composition MUST supply the cover itself
        # (rescu_ext.SundqvistCoverOverride after this term, physics=rescu_forced_sqcld) and radiation MUST use the host's
        # 1-moment radii (radii="host1m": prescribed CDNC profile + ECHAM effective radii on ResCu's grid-mean qc/qi). The
        # cloud_weights file is still loaded (API unchanged) but never evaluated, so its parameters receive no gradient.
        if cloud_net not in ("nn", "none"):
            raise ValueError(f"unknown cloud_net mode {cloud_net!r}")
        self._cloud_net_none = cloud_net == "none"
        if self._cloud_net_none and self._publish_radii:
            raise ValueError('cloud_net="none" needs radii="host1m" (no NN numbers for the M2005 radii)')
        if vertical_remap not in ("window", "cam5"):
            raise ValueError(f"unknown vertical_remap {vertical_remap!r}")
        self._remap = vertical_remap == "cam5"
        # EXPERIMENT (2026-09-19): take the NN's FLUXQ/FLUXT/SPPS inputs from
        # the SPCAM training January climatology instead of the host.
        self._prescribed_tphysac = prescribed_tphysac   # the loaded fields become self._presc (nnx.Variable) in cache_coords
        if self._remap:
            # CAM5 hybrid table as concrete constants (built OUTSIDE the
            # traced call: HybridCoordinates does numpy work on its inputs).
            from jcm.physics.echam.echam_levels import get_echam_levels
            cam = get_echam_levels(_NN_LEVS)
            self._cam_ab = nnx.Variable({
                "a": jnp.asarray(np.asarray(cam.a_boundaries), dtype=jnp.float32),
                "b": jnp.asarray(np.asarray(cam.b_boundaries), dtype=jnp.float32)})
        if seed_physics not in ("persistence", "tiedtke"):
            raise ValueError(f"unknown seed_physics {seed_physics!r}")
        if seed_physics == "tiedtke":
            from jcm.physics.convection.tiedtke_nordeng.tiedtke_nordeng import (
                ConvectionParameters,
                TiedtkeConvection,
            )
            # cu_lmfmid=False: skip the mid-level trigger so no omega
            # dycore requirement leaks through this term (fine for a
            # few seed steps; deep + shallow triggers stay active).
            self._seed_tiedtke = TiedtkeConvection(
                ConvectionParameters.default().replace(cu_lmfmid=False))
        else:
            self._seed_tiedtke = None

    def initial_carry_state(self, coords) -> dict:
        """Size the ``rescu`` slot to the NN's 30 levels.

        The seq2 memory lives in the NN frame regardless of the model's
        level count (so L30 checkpoints stay layout-compatible with the
        L38 extended grid); the ``clouds`` slot stays full-column.
        """
        slots = super().initial_carry_state(coords)
        if coords.nodal_shape[0] != _NN_LEVS:
            col_shape = (
                coords.horizontal.nodal_shape[0]
                * coords.horizontal.nodal_shape[1],
            )
            slots["rescu"] = ResCuData.zeros(
                col_shape, _NN_LEVS, applied_nlev=coords.nodal_shape[0])
        return slots

    @classmethod
    def required_tracers(cls) -> tuple[TracerSpec, ...]:
        """qc/qi ride as advected tracers (the CLDLIQ/CLDICE analog)."""
        return (
            TracerSpec("qc", units="kg/kg"),
            TracerSpec("qi", units="kg/kg"),
        )

    def withheld_output_keys(self) -> tuple[str, ...]:
        """Hide the seq2 memory and anchors from the netCDF output."""
        block_fields = ("dq_crm", "spdt", "ql", "tl", "divq_ls", "divt_ls",
                        "qc", "qi", "fluxq", "fluxt", "spps")
        keys = [f"rescu.{slot}.{f}" for slot in ("prev", "prev2")
                for f in block_fields]
        keys += ["rescu.q_hist", "rescu.t_hist"]
        return tuple(keys)

    def cache_coords(self, coords) -> None:
        if self._prescribed_tphysac:
            from jcm.physics.forcing.prescribed_tphysac import PrescribedTphysac
            self._presc = nnx.Variable(PrescribedTphysac(self._prescribed_tphysac).columns(
                coords, int(coords.nodal_shape[0])))
        lat, lon = column_lat_lon(coords.horizontal)
        self._lats = nnx.Variable(lat * 180.0 / jnp.pi)
        self._lons = nnx.Variable(lon * 180.0 / jnp.pi)
        # Nodal (nlon, nlat) for smooth_forcings: the vectorize_columns
        # path hands the term flattened (nlev, ncols) state, so the
        # horizontal geometry must come from coords, not in_shape.
        self._nodal_hw = tuple(int(s) for s in coords.horizontal.nodal_shape)
        # Spectral transform pair for consistent_forcing (static object,
        # not a parameter; its matmul precision follows the dycore's).
        self._horizontal = coords.horizontal

    # ------------------------------------------------------------------

    def __call__(
        self,
        state: PhysicsState,
        diagnostics: dict,
        forcing: ForcingData,
        terrain: TerrainData,
    ) -> tuple[PhysicsTendency, dict]:
        nlev = state.temperature.shape[0]
        in_shape = state.temperature.shape
        ncols = int(np.prod(in_shape[1:]))
        dt = diagnostics["_dt_seconds"]
        params = self.net_params.get_value()
        norms = self._norms.get_value()

        # NN frame: the nets are fixed to the 30 CAM5 levels — the
        # BOTTOM 30 layers of the (top-first) column. On the pure L30
        # grid ``ext == 0`` and the slices are no-ops; on extended
        # grids (L38) the top ``ext`` layers see zero NN tendency and
        # zero cloud, and everything below runs in the 30-level window.
        if self._remap:
            # vertical_remap="cam5": the model column (any hybrid grid,
            # top-first) is interpolated linearly in ln(p) onto the CAM5
            # 30-level column of the same surface pressure; outputs go
            # back the same way with zero above the CAM5 lid (2.26 hPa).
            cam_ab = self._cam_ab.get_value()
            p_half_m = jnp.reshape(diagnostics["pressure_half"], (nlev + 1, ncols))
            p_full_m = jnp.reshape(diagnostics["pressure_full"], (nlev, ncols))
            spps = p_half_m[-1]                               # surface [Pa]
            p_half = (cam_ab["a"][:, None]
                      + cam_ab["b"][:, None] * spps[None, :])       # (31, ncols)
            p_full = 0.5 * (p_half[:-1] + p_half[1:])
            pdel = p_half[1:] - p_half[:-1]                   # [Pa], > 0
            lnp_m = jnp.log(p_full_m)
            lnp_nn = jnp.log(p_full)
            _to_nn = jax.vmap(lambda y, xs, xd: jnp.interp(xd, xs, y),
                              in_axes=(1, 1, 1), out_axes=1)
            _to_model = jax.vmap(
                lambda y, xs, xd: jnp.interp(xd, xs, y, left=0.0),
                in_axes=(1, 1, 1), out_axes=1)

            def cols(x):
                return _to_nn(jnp.reshape(x, (nlev, ncols)), lnp_m, lnp_nn)

            def pad_top(y):
                return _to_model(y, lnp_nn, lnp_m)
            ext = 0
        else:
            ext = nlev - _NN_LEVS
            if ext < 0:
                raise ValueError(
                    f"ResCu needs the 30 CAM5 levels as the bottom of the "
                    f"column; got nlev={nlev} (use vertical_remap='cam5' "
                    f"for other grids)")

            def cols(x):
                return jnp.reshape(x, (nlev, ncols))[ext:]

            def pad_top(x):
                if ext == 0:
                    return x
                return jnp.concatenate(
                    [jnp.zeros((ext,) + x.shape[1:], x.dtype), x], axis=0)

            p_full = cols(diagnostics["pressure_full"])
            p_half = jnp.reshape(diagnostics["pressure_half"], (nlev + 1, ncols))
            spps = p_half[-1]                                 # surface [Pa]
            pdel = (p_half[1:] - p_half[:-1])[ext:]           # [Pa], > 0

        # ---- t0 inputs, in net units (top-first columns) ----
        t_now = cols(state.temperature)                       # K
        qv_now = cols(state.specific_humidity)                # kg/kg (numeric)
        qc_tr = cols(state.tracers["qc"])                     # kg/kg
        qi_tr = cols(state.tracers["qi"])                     # kg/kg
        phi = cols(state.geopotential)                        # m²/s²
        nlev = _NN_LEVS   # every (nlev, ncols) array below is NN-frame

        vdiff = diagnostics.get("vertical_diffusion")
        if vdiff is not None:
            lhf = jnp.reshape(vdiff.surface_latent_heat, (ncols,))
            shf = jnp.reshape(vdiff.surface_sensible_heat, (ncols,))
        else:  # column tests / first structural probe
            lhf = jnp.zeros((ncols,))
            shf = jnp.zeros((ncols,))
        fluxq = lhf / HLATV                                   # kg/m²/s
        fluxt = shf / CP                                      # K·kg/m²/s
        if getattr(self, "_presc", None) is not None:
            from jcm.physics.forcing.prescribed_tphysac import pick
            pr = self._presc.get_value()
            # step index k = this step (carry.steps_done counts completed
            # steps; the carry is read below, so use the previous-step
            # diagnostics directly here). pick() handles the climatology,
            # per-step sequence and annual daily-cycle file kinds.
            rc = diagnostics.get("rescu")
            k = rc.steps_done if rc is not None else 0
            p = pick(pr, k)
            fluxq = p["fluxq"]; fluxt = p["fluxt"]; spps = p["spps"]

        rad = diagnostics.get("radiation")
        lwup = (jnp.reshape(rad.surface_lw_up, (ncols,))
                if rad is not None else jnp.zeros((ncols,)))
        mu0 = current_cos_zenith(
            forcing.solar, self._lons.get_value(), self._lats.get_value(),
        )
        solin = (direct_solar_irradiance(
            forcing.solar.orbital_phase, self._solar_constant)
            * jnp.maximum(jnp.reshape(mu0, (ncols,)), 0.0))
        landfrac = jnp.reshape(terrain.fmask, (ncols,))

        # Carry slots are absent in the carry-less structural probe
        # (get_empty_data traces with prev_physics_data=None) — fall back
        # to the zero seed, the same pattern as SundqvistCloudFraction.
        carry: ResCuData = diagnostics.get("rescu")
        if carry is None:
            carry = ResCuData.zeros((ncols,), nlev, applied_nlev=in_shape[0])
        steps = carry.steps_done
        seeded = steps >= 1
        active = steps >= self._seed_steps

        # Seed-physics tendencies (all in the NN window; zeros in the
        # deployed persistence mode, Tiedtke-Nordeng in the begincouple
        # analog). They drive the model AND fill the seq2 memory during
        # the seed steps, exactly as HyCAM's conventional-physics
        # prelude does; every jnp.where(active, ...) below reduces to
        # the persistence behaviour when the seeds are zero.
        if self._seed_tiedtke is not None:
            tdk_diags = diagnostics
            if diagnostics.get("clouds") is None:
                # carry-less structural trace: Tiedtke hard-indexes
                # diagnostics["clouds"] (it advances qc/qi there)
                tdk_diags = {**diagnostics,
                             "clouds": CloudData.zeros((ncols,), in_shape[0])}
            tdk_tend, _ = self._seed_tiedtke(
                state, tdk_diags, forcing, terrain)
            def seedcol(x):
                return cols(x)
            seed_dq = seedcol(tdk_tend.specific_humidity)
            seed_dt = seedcol(tdk_tend.temperature)
            seed_dqc = seedcol(tdk_tend.tracers["qc"])
            seed_dqi = seedcol(tdk_tend.tracers["qi"])
            seed_du = jnp.reshape(tdk_tend.u_wind, in_shape)
            seed_dv = jnp.reshape(tdk_tend.v_wind, in_shape)
        else:
            seed_dq = seed_dt = jnp.zeros_like(t_now)
            seed_dqc = seed_dqi = jnp.zeros_like(t_now)
            seed_du = seed_dv = jnp.zeros(in_shape)

        divq = jnp.where(seeded, (qv_now - carry.q_hist) / dt, 0.0)
        divt_raw = jnp.where(seeded, (t_now - carry.t_hist) / dt, 0.0)
        nodal_hw = getattr(self, "_nodal_hw", None)
        if (self._smooth_forcings and nodal_hw is not None
                and ncols == nodal_hw[0] * nodal_hw[1]):
            # Diagnostic mode (2026-09-06 emergence analysis): the
            # training host's FV advection keeps divq/divt free of
            # grid-scale structure, while this spectral/SL host lets
            # the NN's own latticed drying re-enter through the 1/dt
            # forcing reconstruction and self-amplify (the moisture-
            # channel instability). Two 1-2-1 passes on the horizontal
            # return the forcing inputs to the training distribution.
            nlon, nlat = nodal_hw

            def _sm(x):
                v = jnp.reshape(x, (x.shape[0], nlon, nlat))
                for _ in range(2):
                    p = jnp.pad(v, ((0, 0), (1, 1), (0, 0)), mode="wrap")
                    v = 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
                    p = jnp.pad(v, ((0, 0), (0, 0), (1, 1)), mode="edge")
                    v = (0.25 * p[:, :, :-2] + 0.5 * p[:, :, 1:-1]
                         + 0.25 * p[:, :, 2:])
                return jnp.reshape(v, x.shape)

            divq = _sm(divq)
            divt_raw = _sm(divt_raw)
        divt = divt_raw

        # ---- seq2 memory with cold-start persistence substitution ----
        cur_seed = ResCuMemoryBlock(
            dq_crm=seed_dq, spdt=seed_dt,
            ql=qv_now, tl=t_now, divq_ls=divq, divt_ls=divt,
            qc=jax.lax.stop_gradient(qc_tr) if self._condensate_input_detach else qc_tr,   # 2026-10-30
            qi=jax.lax.stop_gradient(qi_tr) if self._condensate_input_detach else qi_tr,
            fluxq=fluxq, fluxt=fluxt, spps=spps,
        )
        m1 = _tree_where(steps >= 1, carry.prev, cur_seed)    # t-1
        m2 = _tree_where(steps >= 2, carry.prev2, m1)         # t-2

        def _pos(block):
            # Deployed pre-net memory positivity: qc/qi < 0 -> 1e-12.
            return ResCuMemoryBlock(
                dq_crm=block.dq_crm, spdt=block.spdt, ql=block.ql,
                tl=block.tl, divq_ls=block.divq_ls, divt_ls=block.divt_ls,
                qc=jnp.where(block.qc < 0.0, 1.0e-12, block.qc),
                qi=jnp.where(block.qi < 0.0, 1.0e-12, block.qi),
                fluxq=block.fluxq, fluxt=block.fluxt, spps=block.spps,
            )
        m1 = _pos(m1)
        m2 = _pos(m2)

        # ---- assemble the 32-channel input (earliest block first) ----
        def block_channels(b):
            surf = [b.fluxq, b.fluxt, b.spps]
            profs = [b.dq_crm, b.spdt, b.ql, b.tl,
                     b.divq_ls, b.divt_ls, b.qc, b.qi]
            return profs + [jnp.broadcast_to(s, (nlev, ncols)) for s in surf]

        t0_channels = (
            [qv_now, t_now, divq, divt]
            + [jnp.broadcast_to(s, (nlev, ncols))
               for s in (fluxq, fluxt, spps, solin, lwup, landfrac)]
        )
        x = jnp.stack(block_channels(m2) + block_channels(m1) + t0_channels)
        x = jnp.transpose(x, (2, 0, 1)).astype(t_now.dtype)   # (ncols, 32, nlev)
        x = normalize(x, norms["super_in_max"], norms["super_in_min"])
        # Deployed degenerate-channel guard (inputs_max <= 1e-29 -> 0).
        x = jnp.where(norms["super_in_max"][None, :, None] <= 1e-29, 0.0, x)
        if self._qcqi_branch:
            y = resnet1d_apply_qcqi_branch(params["super"], params["qcqi_branch"], x, self._n_blocks_super)
        else:
            y = resnet1d_apply(params["super"], x, self._n_blocks_super)
        y = denormalize(y, norms["super_out_max"], norms["super_out_min"])
        y = jnp.transpose(y, (1, 2, 0))                       # (4, nlev, ncols)
        dq_raw, spdt_raw, qc_raw, qi_raw = y
        if self._frozen_condensate:                              # 2026-10-26: qc/qi from the frozen untrained copy
            fz = self.frozen_params.get_value()
            if "qcqi_branch" in fz:
                yf0 = resnet1d_apply_qcqi_branch(fz["super"], fz["qcqi_branch"], x, self._n_blocks_super)
            else:
                yf0 = resnet1d_apply(fz["super"], x, self._n_blocks_super)
            yf0 = jnp.transpose(denormalize(yf0, norms["super_out_max"], norms["super_out_min"]), (1, 2, 0))
            qc_raw, qi_raw = yf0[2], yf0[3]

        lev = jnp.arange(nlev)[:, None]
        qv_mask = (lev >= self._active_top)                # deployed: _QV_TOP = 6 (72 hPa); 2026-10-25 active_top_level override
        dq_sp = jnp.where(qv_mask, dq_raw, 0.0)               # kg/kg/s
        spdt = spdt_raw                                       # K/s, all levels
        if self._heat_top_mask:
            spdt = jnp.where(qv_mask, spdt, 0.0)              # 2026-10-25: no dT above the dq/qc top
        if self._cloud_outputs_stop_grad:
            qc_raw = jax.lax.stop_gradient(qc_raw)            # 2026-10-25: cloud outputs carry no gradient
            qi_raw = jax.lax.stop_gradient(qi_raw)
        qc_sp = jnp.where(qv_mask, jnp.maximum(qc_raw, 0.0), 0.0)
        qi_sp = jnp.where(t_now > 273.15, 0.0, jnp.maximum(qi_raw, 0.0))
        if self._active_top != _QV_TOP:                          # 2026-10-26: qi shares the active top (deployed: no top mask on qi)
            qi_sp = jnp.where(qv_mask, qi_sp, 0.0)
        if self._phase_t_ice is not None:                        # 2026-10-29: phase by temperature, the net gives the total only
            ctot = qc_sp + qi_sp
            t_ph = jax.lax.stop_gradient(t_now) if self._phase_detach_t else t_now
            fice = jnp.clip((273.15 - t_ph) / (273.15 - self._phase_t_ice), 0.0, 1.0)
            qi_sp = fice * ctot
            qc_sp = (1.0 - fice) * ctot

        if self._rectifiers:
            # ---- rectifiers (deployed order and ranges) ----
            clip_bot = nlev - 1 - _CLIP_BOTTOM_OFFSET         # Fortran pver-8
            dtlim = fixers.dse_tendency_limit(t_now, phi, dt)
            dqlim = fixers.q_tendency_limit(qv_now, dt)
            delq = fixers.saturation_deficit_rate(p_full, t_now, qv_now, dt)

            heat_mask = (lev >= _HEAT_CLIP_TOP) & (lev <= clip_bot)
            mag_t = jnp.minimum(jnp.abs(spdt * CP), jnp.abs(dtlim)) / CP
            spdt = jnp.where(heat_mask, jnp.sign(spdt) * mag_t, spdt)

            q_mask = (lev >= self._active_top) & (lev <= clip_bot)
            mag_q = jnp.minimum(jnp.abs(dq_sp), jnp.abs(dqlim) + jnp.abs(delq))
            dq_sp = jnp.where(q_mask, jnp.sign(dq_sp) * mag_q, dq_sp)

        # Negative-moisture floor (latent-heat compensation disabled, as
        # deployed). The tiny 1e-12/dt subtraction when q stays positive
        # is faithful too. Kept even with rectifiers off: negative vapour
        # is unrunnable (microphysics/radiation), not a style choice.
        q_next = qv_now + dt * dq_sp
        floor_adj = jnp.minimum(1.0e-12, q_next) / dt
        dq_sp = jnp.where(qv_mask, dq_sp - floor_adj, dq_sp)

        # ---- precip from the (rectified) moistening (kg/m²/s) ----
        active_pdel = jnp.where(qv_mask, pdel, 0.0)
        precip0 = -jnp.sum(dq_sp * active_pdel, axis=0) / GRAVIT

        if self._rectifiers:
            # ---- sequential internal state updates (CAM physics_update
            # order): ResCu ptend -> correct_RH -> ne_precip ----
            t1 = t_now + dt * spdt
            q1 = qv_now + dt * dq_sp
            drh_t, drh_q = fixers.correct_rh(
                p_full, t1, q1, dt, tau=self._rh_tau)
            t2 = t1 + drh_t
            q2 = q1 + drh_q
            precip1 = precip0 - jnp.sum(drh_q * pdel, axis=0) / dt / GRAVIT
            necp = jnp.minimum(0.0, precip1)
            precip_final = jnp.maximum(precip1, 0.0)
            dne_t, dne_q = fixers.ne_precip_tendencies(
                necp, q2, t2, pdel, qv_mask.astype(q2.dtype),
            )
            t3 = t2 + dt * dne_t
            q3 = q2 + dt * dne_q
        else:
            # rectifiers=False (diagnostic mode, 2026-09-06): apply the RAW
            # NN tendencies — no CFL clips, no correct_RH, no ne_precip —
            # to isolate whether the deployed fixer chain (whose behaviour
            # in this host may differ from CAM) creates or feeds the
            # grid-point-lattice precip disease. Negative column moistening
            # is reported as zero precip with no vapour removal.
            t3 = t_now + dt * spdt
            q3 = qv_now + dt * dq_sp
            precip_final = jnp.maximum(precip0, 0.0)
            if self._rh_corrector:                               # 2026-11-03 (user: 'activate the RH corrector'): correct_RH alone,
                drh_t, drh_q = fixers.correct_rh(                #  RH > 1 relaxed toward 1 over rh_tau with condensational heating,
                    p_full, t3, q3, dt, tau=self._rh_tau)        #  the removed vapour added to the surface precip; no clips, no ne_precip
                t3 = t3 + drh_t
                q3 = q3 + drh_q
                precip_final = jnp.maximum(precip0 - jnp.sum(drh_q * pdel, axis=0) / dt / GRAVIT, 0.0)

        dq_total = (q3 - qv_now) / dt                          # kg/kg/s
        dt_total = (t3 - t_now) / dt                           # K/s
        dq_total = jnp.where(active, dq_total, seed_dq)
        dt_total = jnp.where(active, dt_total, seed_dt)
        if self._active_top != _QV_TOP:                          # 2026-10-26: nothing from this term above the active top, fixers included
            dq_total = jnp.where(qv_mask, dq_total, 0.0)         # (the correct_RH relaxation had been heating the stratosphere at +3 K/day
            dt_total = jnp.where(qv_mask, dt_total, 0.0)         #  where the drifted ice made it supersaturated)
        precip_final = jnp.where(
            active, precip_final,
            jnp.maximum(-jnp.sum(seed_dq * active_pdel, axis=0) / GRAVIT,
                        0.0))

        # ---- cloud net on the super outputs (same step, as deployed) ----
        if self._cloud_net_none:                              # 2026-10-30: no NN-cloud; cover from the host (Sundqvist override)
            yf = jnp.zeros((6, nlev, ncols), t_now.dtype)
        else:
            xf_list = [t_now, qc_sp, qi_sp, jnp.broadcast_to(spps, (nlev, ncols))]
            if self._cloud_qv_input:   # deployed qvfix: pre-NN t0 vapour (QL) as channel 1
                xf_list = [qv_now] + xf_list
            xf = jnp.stack(xf_list)
            xf = jnp.transpose(xf, (2, 0, 1)).astype(t_now.dtype)
            # No degenerate-channel input guard here: the deployed Fortran
            # applies its (inputs_max <= 1e-29 -> 0) guard to the super net
            # only; the cloud net's inputs are normalized bare.
            xf = normalize(xf, norms["cloud_in_max"], norms["cloud_in_min"])
            yf = resnet1d_apply(params["cloud"], xf, self._n_blocks_cloud)
            if self._cloud_net_detach:
                yf = jax.lax.stop_gradient(yf)                    # 2026-10-30: NN-cloud frozen diagnostic
            yf = denormalize(yf, norms["cloud_out_max"], norms["cloud_out_min"])
            yf = jnp.transpose(yf, (1, 2, 0))                     # (6, nlev, ncols)
        spnc_raw, spni_raw, spqs_raw, spns_raw, cloud_raw, cldfsnow_raw = yf

        liq = qc_sp > 1.0e-16
        cold = (qi_sp > 1.0e-16) & (t_now < 273.15)
        nc = jnp.where(liq, jnp.clip(spnc_raw, 1.0e-4, 1.0e11), 0.0)
        ni = jnp.where(cold, jnp.clip(spni_raw, 1.0e-9, 1.0e9), 0.0)
        qs = jnp.where(cold, jnp.clip(spqs_raw, 1.0e-16, 5.0e-2), 0.0)
        ns = jnp.where(cold, jnp.clip(spns_raw, 1.0e-10, 1.0e8), 0.0)
        # cldfsnow keeps the deployed clip for contract completeness but
        # has no consumer here (no snow-optics pathway; see docstring).
        _cldfsnow = jnp.where(cold, jnp.clip(cldfsnow_raw, 0.0, 1.0), 0.0)
        cld = jnp.clip(cloud_raw, 0.0, 1.0)
        nc = jnp.where(active, nc, 0.0)
        ni = jnp.where(active, ni, 0.0)
        qs = jnp.where(active, qs, 0.0)
        ns = jnp.where(active, ns, 0.0)
        cld = jnp.where(active, cld, 0.0)

        # Snow is not radiatively active (see module docstring): jcm's
        # cloud optics has no snow category, so radiation sees the NN
        # cloud fraction, ice mass and MG effective radii directly;
        # qs/ns/cldfsnow have no radiative consumer.
        if self._cloud_net_none:                              # 2026-10-30: no NN numbers -> no M2005 radii (host1m publishes none)
            effl = jnp.zeros_like(qc_sp); effi = jnp.zeros_like(qi_sp)
        else:
            effl, effi, _res_snow, _des = m2005_effradius(
                qc_sp, nc, qi_sp, ni, qs, ns, cld, p_full, t3,
            )

        # ---- snow partition of surface precip (deployed hard switch on
        # the 2 m reference temperature; nearest available analog is the
        # lowest-model-level temperature) ----
        surface = diagnostics.get("surface")
        t_ref = getattr(surface, "temperature_2m", None) if surface is not None else None
        t_ref = jnp.reshape(t_ref, (ncols,)) if t_ref is not None else t3[-1]
        precip_snow = jnp.where(t_ref <= 273.15, precip_final, 0.0)

        # ---- publish CloudData for radiation (same-step; grid-mean) ----
        rho_low = p_full / (287.15 * t3)
        clouds_prev: CloudData = diagnostics.get("clouds")
        if clouds_prev is None:
            clouds_prev = CloudData.zeros((ncols,), in_shape[0])
        # CloudData is full-column for radiation: extension levels (if
        # any) carry zero cloud.
        if self._publish_radii:
            rel_pub = pad_top(jnp.where(active, effl, 0.0))
            rei_pub = pad_top(jnp.where(active, effi, 0.0))
        else:
            # radii="host1m" (2026-09-06): publish NO microphysical radii
            # so rrtmgp falls back per-entry to its 1M diagnostics
            # (cdnc-scaled liquid re; Moss/Foot in-cloud-IWC ice). The
            # NN-cloud then contributes only CLOUD and the condensate,
            # sidestepping the OOD SPNI -> railed re_ice pathway.
            rel_pub = jnp.zeros((in_shape[0], ncols))
            rei_pub = jnp.zeros((in_shape[0], ncols))
        clouds = clouds_prev.copy(
            cloud_fraction=pad_top(cld),
            qc=pad_top(jnp.where(active, qc_sp, 0.0)),
            qi=pad_top(jnp.where(active, qi_sp, 0.0)),
            r_eff_liq=rel_pub,
            r_eff_ice=rei_pub,
            droplet_number=pad_top(nc * rho_low),
            precip_rain=precip_final - precip_snow,
            precip_snow=precip_snow,
        )

        # ---- tendencies (kg/kg/s, the numeric convention throughout) ----
        qc_tend = jnp.where(active, (qc_sp - qc_tr) / dt, seed_dqc)
        qi_tend = jnp.where(active, (qi_sp - qi_tr) / dt, seed_dqi)
        tendency = PhysicsTendency(
            u_wind=jnp.where(active, jnp.zeros(in_shape), seed_du),
            v_wind=jnp.where(active, jnp.zeros(in_shape), seed_dv),
            temperature=jnp.reshape(pad_top(dt_total), in_shape),
            specific_humidity=jnp.reshape(pad_top(dq_total), in_shape),
            tracers={
                "qc": jnp.reshape(pad_top(qc_tend), in_shape),
                "qi": jnp.reshape(pad_top(qi_tend), in_shape),
            },
        )

        # ---- update the carry (memory stores the post-CFL/floor net
        # tendencies and post-positivity condensate, NOT the RH/ne_precip
        # corrections — the deployed convention) ----
        real_block = ResCuMemoryBlock(
            dq_crm=dq_sp, spdt=spdt, ql=qv_now, tl=t_now,
            divq_ls=divq, divt_ls=divt, qc=qc_sp, qi=qi_sp,
            fluxq=fluxq, fluxt=fluxt, spps=spps,
        )
        new_prev = _tree_where(active, real_block, cur_seed)
        if (self._consistent_forcing and nodal_hw is not None
                and ncols == nodal_hw[0] * nodal_hw[1]):
            # Anchor on the T63-projected APPLIED tendency (full model
            # column, as the dycore sees it), brought back to the NN frame.
            nlon, nlat = nodal_hw; H = self._horizontal

            def _proj(x):
                v = jnp.reshape(x, (x.shape[0], nlon, nlat))
                v = H.to_nodal(H.to_modal(v))
                return jnp.reshape(v, x.shape)
            # ``cols`` cannot be reused here: ``nlev`` was rebound to the
            # NN frame above, so reduce the full column explicitly.
            def _to_frame(full):
                if self._remap:
                    return _to_nn(full, lnp_m, lnp_nn)
                return full[ext:]
            q_anchor = qv_now + dt * _to_frame(_proj(pad_top(dq_total)))
            t_anchor = t_now + dt * _to_frame(_proj(pad_top(dt_total)))
        else:
            q_anchor = jnp.where(active, q3, qv_now + dt * seed_dq)
            t_anchor = jnp.where(active, t3, t_now + dt * seed_dt)
        new_carry = ResCuData(
            prev=new_prev,
            prev2=m1,
            q_hist=q_anchor,
            t_hist=t_anchor,
            steps_done=steps + 1,
            precip=precip_final,
            precip_snow=precip_snow,
            dq_applied=pad_top(dq_total),
            dt_applied=pad_top(dt_total),
        )

        return tendency, {**diagnostics, "clouds": clouds, "rescu": new_carry}

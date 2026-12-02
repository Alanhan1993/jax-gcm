# ..._toa_wind_lr_ema.py (2026-11-28, user: "can we use the ema in our training?" ... "probably ema is better"): = ..._toa_wind_lr.py + an exponential moving average (EMA)
# of the trainable weights, as the EMATracker of ACE (fme/core/ema.py). --ema-decay D > 0 keeps a shadow copy that after every optimiser step moves toward the live weights,
# ema <- ema - (1 - d) (ema - w), d = min(D, (1 + n) / (10 + n)) with n the number of EMA updates (faster at the start, so the average does not stay at the seed).
# The optimiser keeps working on the live weights; the EMA is only saved (train_state.pkl: ema_params, ema_n) and exported next to every normal export with the tag
# suffix _ema (super_epoch1_2of8_ema.npz, cloud_..._ema.npz, wind_..._ema.npz), so a test chain can run either set. Default 0 = off = the trainer it was copied from.
# The EMA is kept on the host in float64 (first pre-flight: in float32 the small steps of the average are rounded on the few weights of size 4 to 11) and written as float32.
# Skipped (non-finite) updates do not move the EMA. The frozen NN-cloud leaves never change, so their EMA is the same weights.
# ..._toa_wind.py (2026-11-26): = ..._plin_toa.py + export of the wind net (wind_<tag>.npz) when the rescu_wind term is in the model. No other change: the wind
# net is trained because its weights sit under "net_params" (the existing selector).
"""train_episodes_..._rh_interactive_swind_xov.py (2026-11-15): = _swind + --extra-override (';'-separated hydra overrides, e.g. the CMT term).
: = the interactive trainer + --sfc-wind-weight W --sea-mask F: W x the
area-weighted mean over open water of (u-u_ERA5)^2+(v-v_ERA5)^2 at the LOWEST model level at every 6-h instant (m^2/s^2), averaged
over the instants; the mass-weighted wind term gives that layer < 1 %% of its weight. Mask F = npz ocean_fraction (nlon, nlat).
Original header:
[6-h precip variant of train_episodes_sm.py, 2026-10-10: --precip-6h scores the precipitation term on 6-h blocks against the
6-hourly IMERG in targets6h.npz (add_imerg6h_targets.py) instead of daily means; identical otherwise.]
Phase 2 of a training iteration: PROPAGATE the window error through JCM and OPTIMISE the ResCu nets (2026-09-27, v3).

Consumes the episode batch written by generate_episodes.py (state.ckpt + targets.npz per episode). For each episode:
load the window start state, roll the window out inside the gradient (straight-line python-unrolled steps with per-step
jax.checkpoint, nested groups for long windows: a checkpoint inside a lax.scan body gives NaN gradients in jax 0.11.1),
loss = sqrt-space daily-mean precipitation vs IMERG + mass-weighted wind MSE vs ERA5 (levels below 60 hPa) at the 6-h
instants + a global-mean precipitation penalty, one Adam step on the ResCu super + cloud nets. Checkpoints weights +
optimiser state + position after EVERY step (resumable across short-wall GPU jobs).
ONE model serves all years: the year's forcing (ERA5 flux file etc.) and the year's clock origin (days since 1970 of
YEAR-01-01, the episodes' sim_time reference) are jit ARGUMENTS, so there is one compiled executable.
Gradient through radiation: JCM_RRTMGP_COL_CHUNKS=32 (full gradient, ~40 GB) or --stop-grad rrtmgp_radiation (~29 GB).
usage: train_episodes.py --episodes runs/train/episodes/s1 --run runs/train/runs/s1 [--window-steps 12] [--epochs 3]
       [--lr 3e-6] [--wind-weight 0.05] [--gmean-weight 100] [--stop-grad rrtmgp_radiation] [--max-steps N] [--group 0]
env: jcm_dev, PYTHONPATH=jax-gcm-dev, one GPU (batch node: the compile needs ~58 GB host memory)."""
import argparse, time, os, sys, json, glob, datetime as dt, pickle
import jax
import dinosaur.jax_numpy_utils as _u
_u.FLOAT32_DOT_ALGORITHM = jax.lax.Precision.HIGHEST
import dinosaur.spherical_harmonic as _sh
for _n in dir(_sh):
    if "ALGORITHM" in _n and "DOT" in _n:
        setattr(_sh, _n, jax.lax.Precision.HIGHEST)
import jax.numpy as jnp, numpy as np, optax
import jax_datetime as jdt
from flax import nnx
from hydra import compose, initialize_config_dir
import jcm_compat   # sso / merged-tree (v3 clock) API differences

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", required=True); ap.add_argument("--run", required=True)
ap.add_argument("--window-steps", type=int, default=12); ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--lr", type=float, default=3e-6); ap.add_argument("--wind-weight", type=float, default=0.05)
ap.add_argument("--gmean-weight", type=float, default=100.0, help="penalty weight on (window global-mean P minus IMERG global-mean P)^2 in (mm/day)^2; guards the dry/wet-world solution")
ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--stop-grad", default="")
ap.add_argument("--qcqi-branch-weights", default="", help="2026-10-25 (+q NN-cloud of the HyCAM revision): the Qc/Qi branch npz -> +physics.terms.rescu_convection.qcqi_branch_weights")
ap.add_argument("--cloud-qv-input", action="store_true", help="2026-10-25: the 5-input NN-cloud (vapour as channel 1) -> +physics.terms.rescu_convection.cloud_qv_input=true")
ap.add_argument("--norms", default="", help="2026-10-25: norms npz override (rescu_norms_cloudretrain.npz for the +q cloud net)")
ap.add_argument("--wind-top-hpa", type=float, default=60.0, help="2026-10-25: the wind loss covers levels with p_mid >= this (hPa); default 60 = the old cutoff")
ap.add_argument("--active-top-level", type=int, default=-1, help="2026-10-25: +physics.terms.rescu_convection.active_top_level=N (first active NN level for dq/qc/precip and the dT mask; -1 = deployed 72 hPa, 8 = 103 hPa)")
ap.add_argument("--frozen-condensate-super", default="", help="2026-10-26: npz of the UNTRAINED super net whose qc/qi outputs replace the trained net's (frozen condensate; the trunk drift moved the ice 20x in one epoch)")
ap.add_argument("--frozen-condensate-branch", default="", help="2026-10-26: the untrained Qc/Qi branch for the frozen condensate in the +q configuration")
ap.add_argument("--no-rectifiers", action="store_true", help="2026-10-26 (user: remove the fixers, keep only the two positivity floors): +physics.terms.rescu_convection.rectifiers=false")
ap.add_argument("--phase-t-ice", type=float, default=0.0, help="2026-10-29: +physics.terms.rescu_convection.condensate_phase_by_t=T (net qc+qi = total condensate; all ice at T <= T K, all liquid at 0 C, linear between; 0 = off)")
ap.add_argument("--phase-detach-t", action="store_true", help="2026-10-29: +physics.terms.rescu_convection.condensate_phase_detach_t=true (ice fraction from a detached T; the T -> phase -> radiation -> T adjoint loop is cut)")
ap.add_argument("--freeze-cloud", action="store_true", help="2026-10-30: +physics.terms.rescu_convection.cloud_net_detach=true (NN-cloud outputs detached, no gradient to or through the cloud net) and its weights are not updated")
ap.add_argument("--freeze-cloud-weights", action="store_true", help="2026-11-17 (user: freeze NN-cloud weights and just let it pass gradients): the cloud net stays in the differentiable graph (no detach, gradients flow through it to the super net) but its weights get zero updates")
ap.add_argument("--physics", default="rescu_forced", help="2026-10-30 (user: remove the NN-cloud, conventional cloud fraction): hydra physics config name (rescu_forced_sqcld = + rescu_ext.SundqvistCoverOverride after rescu_convection; needs runs/physics_ext on PYTHONPATH)")
ap.add_argument("--cloud-net", default="", help="2026-10-30: physics.terms.rescu_convection.cloud_net=none skips the NN-cloud (zero cover/numbers/snow published; needs --radii host1m and a host cover term)")
ap.add_argument("--radii", default="", help="2026-10-30: physics.terms.rescu_convection.radii=host1m publishes no M2005 radii; rrtmgp uses its own 1M diagnostics (deployed default m2005)")
ap.add_argument("--max-in-cloud", type=float, default=0.0, help="2026-10-30 (user: clip the in-cloud properties): +physics.terms.rrtmgp_radiation.params.max_in_cloud_condensate=X kg/kg (code default 1e-2)")
ap.add_argument("--detach-condensate-input", action="store_true", help="2026-10-30: +physics.terms.rescu_convection.condensate_input_detach=true (qc/qi tracers detached where they enter the super-net memory inputs)")
ap.add_argument("--radiation-interval", type=float, default=0.0, help="2026-10-28 (Duncan: call radiation every 4 steps): RRTMGP call interval in seconds (physics.terms.rrtmgp_radiation.params.radiation_interval; 0 = the config value 3600 s = every 2 steps at dt 30 min; 7200 = every 4 steps, the ECHAM default)")
ap.add_argument("--tq-top-hpa", type=float, default=70.0, help="2026-10-25: the T/q loss covers levels with p_mid >= this (hPa); default 70 = the old cutoff, 0 = every level to the model top")
ap.add_argument("--cloud-stop-grad", action="store_true", help="2026-10-25: physics.terms.rescu_convection.cloud_outputs_stop_grad=true (the super net's qc/qi outputs get no gradient)")
ap.add_argument("--heat-top-mask", action="store_true", help="2026-10-25: physics.terms.rescu_convection.heat_top_mask=true (no dT above the dq/qc top, 72 hPa)")
ap.add_argument("--episode-drop", type=float, default=0.0, help="2026-10-25: DROP an episode (weight 0, like a non-finite one) when its raw gradient norm exceeds this value; the user's hard clip after the s5m run drifted into raw norms of 1e14 (0 = off)")
ap.add_argument("--episode-clip", type=float, default=0.0, help="2026-10-18: clip EACH episode's gradient to this global norm on its device BEFORE the batch mean (0 = off). The logged per-episode grad_norm stays the RAW norm. Stops one exploding 48-h rollout from owning the mean direction; the global --clip then acts on a mean of bounded vectors.")
# NeuralGCM-style schedule (2026-10-11): linear warm-up over --warmup-steps to --lr, constant until --decay-start, then lr x 0.5^((step - decay_start)/decay_every); Adam b2/eps as options (NeuralGCM: 0.95, 1e-6). A scheduled optimiser has a different opt_state tree, so it cannot resume a state saved by the unscheduled one.
# 2026-11-26 (user: "do option 2" = the wind net gets its own, larger learning rate): the wind net of physics_ext/rescu_wind.py is a NEW network that starts at zero output, while the
# other nets are fine-tuned at --lr; at --lr its output weights grew by about 1.3e-6 per update and its tendency stayed 550 times smaller than the physics momentum transport after a
# quarter epoch. --wind-lr > 0 multiplies the Adam update of every leaf under the 'wind' key of net_params by wind_lr / lr (Adam's update is linear in the learning rate, so this IS Adam
# at wind_lr for those leaves, with the same warm-up and decay factor); gradients, clipping and the optimiser state are unchanged. 0 = off (all nets at --lr).
ap.add_argument("--wind-lr", type=float, default=0.0)
ap.add_argument("--ema-decay", type=float, default=0.0, help="2026-11-28: > 0 keeps an exponential moving average of the trainable weights with this decay (see the top of the file); exported with the tag suffix _ema")
ap.add_argument("--warmup-steps", type=int, default=0); ap.add_argument("--decay-start", type=int, default=0); ap.add_argument("--decay-every", type=int, default=0)
ap.add_argument("--adam-b2", type=float, default=0.999); ap.add_argument("--adam-eps", type=float, default=1e-8)
ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimiser steps in this job (0 = all)")
ap.add_argument("--export-every", type=int, default=0, help="2026-11-02 (user: checkpoint save every 1/8 training): ALSO export the weights whenever the epoch position crosses k/N of the epoch (k = 1..N-1; tag epoch{E}_{k}of{N}, E = the 1-based epoch); 0 = epoch ends only")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--interior-diffusion", action="store_true", help="2026-11-11 (user: HyCAM itself ran with CAM's interior diffusion): with --interactive keep the host TTE-TKE diffusion of T and q ON (no deposit_own; the term's default flux mode with no prescribed file), as the rescu_fixedlm_lanczos_orig_sqcld1m_interactive_intdiff_era5init case")
ap.add_argument("--interactive", action="store_true", help="2026-11-11 (user: probe of the interactive 1-day training on the default order): NO prescribed surface flux; the ECHAM bulk surface over the prescribed SST, TTE-TKE couple_surface=true + prescribed_tphysac_mode=deposit_own, exactly the rescu_sqcld interactive 1-yr case of launch_5yr_interactive.sh")
ap.add_argument("--extra-override", default="", help="2026-11-15 (CMT in the training host): extra hydra overrides, ';'-separated, appended to the model config (e.g. +physics.terms.tiedtke_cmt._target_=rescu_cmt_tiedtke.TiedtkeMomentumOnly)")
ap.add_argument("--sfc-wind-weight", type=float, default=0.0, help="2026-11-15 (user: small bottom-wind sea loss): weight of the open-water MSE of the lowest-level wind vs ERA5 at the 6-h instants (m^2/s^2)"); ap.add_argument("--sea-mask", default="", help="npz with ocean_fraction (nlon, nlat) = open-water tile fraction, weights the surface-wind term")
ap.add_argument("--rh-weight", type=float, default=0.0, help="2026-11-04 (user: add an RH part to the loss): weight of the mass-weighted MSE of relative humidity (fraction^2, levels with p_mid >= --tq-top-hpa) against ERA5 at the 6-h instants; RH = q / qsat(T, p) with the CAM vqsatd2 saturation (mixed phase below 0 C) for model and ERA5 alike, p from the model hybrid levels and surface pressure at the instant")
ap.add_argument("--year-cycle", type=int, default=0, help="2026-11-04 (user: the probe must sample all 13 years, not concentrate on one): order the epoch as blocks of N episodes from one year, consecutive blocks cycling through the (shuffled) years, so every update (N = devices x accum) sees a different year; 0 = the year-grouped order")
ap.add_argument("--free-steps", type=int, default=0, help="2026-11-19 (long rollout, short gradient): the first N steps of the window run WITHOUT gradient (the whole carry, state and accumulated loss terms, is stop_gradient-ed after step N); the gradient flows only through the last window-N steps, while the loss value still covers the whole window. N must be a multiple of --group. Full-window gradient norms grow ~1e5 per doubling of the window (1 d 5e2, 2 d 6e7, 4 d 4e12), so 4-day windows could not be trained")
ap.add_argument("--scan-groups", action="store_true", help="run the groups as a lax.scan over checkpointed groups (compiles ONE group; needs group %% 12 == 0 so the wind-instant structure is static)")
ap.add_argument("--alt-group", type=int, default=-1, help="second executable (different group form) used only when the main one gives a NaN gradient; -1 = auto (4 for 12-step windows), 0 = off")
ap.add_argument("--precip-space", default="sqrt", choices=["sqrt", "linear"], help="2026-11-19 (user go): sqrt = the usual squared difference of sqrt(P + 0.1); linear = squared difference of P itself in mm/day, divided by the area-weighted variance of the target over the window (dimensionless, no extra weight to choose), so an error in heavy rain pulls in proportion to its size instead of being divided by sqrt(P)")
ap.add_argument("--precip-weight", type=float, default=1.0, help="weight of the precipitation term in the composite loss (user 2026-10-13: raise it in the curriculum stages); the logged P stays unweighted")
ap.add_argument("--super-weights", default="", help="curriculum (2026-10-13): start the ResCu super net from this exported npz (a previous run's state/super_latest.npz) instead of the config default")
ap.add_argument("--cloud-weights", default="", help="same for the cloud net (state/cloud_latest.npz)")
ap.add_argument("--precip-target", default="imerg", choices=["imerg", "era5"], help="era5 = precipitation term on 6-h blocks vs ERA5 total precipitation (targets6h_era5.npz pr6h, add_era5_6h_targets.py; the ACE2 PRATEsfc quantity; user 2026-10-12) instead of IMERG")
ap.add_argument("--precip-6h", action="store_true", help="precipitation term on 6-h blocks (every INST_EVERY steps) vs the 6-hourly IMERG in targets6h.npz instead of daily means vs targets.npz imerg")
ap.add_argument("--accum", type=int, default=1, help="sub-batches of N_DEV episodes per optimiser step (gradient accumulation; effective batch = devices x accum)")
ap.add_argument("--devices", type=int, default=0, help="episodes per optimiser step = one per GPU (pmap over the local devices; 0 = all local devices); the batch is padded to this size")
ap.add_argument("--cache-probe", action="store_true", help="after the first step: call the batched gradient again with the SAME objects, then with re-stacked objects, and print the times (jit cache diagnosis)")
ap.add_argument("--repeat-call", action="store_true", help="diagnostic: call the batched gradient a second time with the SAME inputs and print its time (cache-hit test)")
ap.add_argument("--alt-selftest", action="store_true", help="also evaluate the alternate executable on the first step and report it (pre-flight check)")
ap.add_argument("--basis-jax", action="store_true", help="store the spherical-harmonic basis as jax arrays (dinosaur basis_as_jax_arrays) so it is captured ONCE instead of ~90 numpy copies per unrolled step (2026-09-28 constant-capture finding)")
ap.add_argument("--jit-step", action="store_true", help="wrap the model step in an inner jax.jit so its constants (numpy Legendre basis etc.) are emitted ONCE and shared by all unrolled steps")
ap.add_argument("--smooth-weight", type=float, default=0.0, help="weight of a sqrt-space MSE on SMOOTHED daily precipitation (binomial 5-point filter applied --smooth-passes times; ~4-6 degrees): position-sensitive, avoids the pixel double penalty")
ap.add_argument("--smooth-passes", type=int, default=2)
ap.add_argument("--corr-weight", type=float, default=0.0, help="weight of (1 - area-weighted tropical pattern correlation) of the daily precipitation map: pure position term, intensity-blind")
ap.add_argument("--tropic-weight", type=float, default=0.0, help="extra latitude weighting of the precipitation terms: multiplier 1 + TW*exp(-(lat/20deg)^2) on top of the cos(lat) area weight, renormalised to mean 1 (TW=2: equator 3x, 20deg 1.7x, 40deg 1.04x)")
ap.add_argument("--T-weight", type=float, default=0.0, help="weight of the mass-weighted tropospheric MSE of temperature (K^2) against ERA5 at the 6-h instants"); ap.add_argument("--q-weight", type=float, default=0.0, help="same for specific humidity in (g/kg)^2"); ap.add_argument("--group", type=int, default=0, help="window loop form: straight-line unrolled steps, each checkpointed, grouped into GROUP-step blocks that are checkpointed again (0 = one group; use 8 for 24-48 steps)")
ap.add_argument("--olr-weight", type=float, default=0.0, help="2026-11-23 (user: ERA5 top-of-atmosphere fluxes as a target, to rectify radiation and cloud directly): weight of the outgoing-longwave term = area-weighted MSE of the 6-h block means of the model's top-of-model upward longwave against ERA5 (targets6h_era5_toa.npz olr6h, add_era5_toa_6h_targets.py), divided by the variance of the ERA5 field over the window (the normalisation of the linear rain term)")
ap.add_argument("--swup-weight", type=float, default=0.0, help="2026-11-23: same for the reflected shortwave, on DAILY means (swup6h averaged over the four blocks of a day: the 6-h blocks carry a sun-position mismatch from the 2-hourly radiation calls that the net cannot remove)")
a = ap.parse_args()
REPO = os.environ.get("JCM_REPO", "/data/yih099/jcm_rescu/jax-gcm-dev"); BC = f"{REPO}/jcm/data/bc/t63"; TERRAIN = os.environ.get("JCM_TERRAIN", f"{BC}/terrain.nc"); ROOT = os.environ.get("JCM_ROOT", "/data/yih099/jcm_rescu"); T = f"{ROOT}/targets"
DT = 1800.0; SPD = int(86400 / DT); n_win = a.window_steps; n_days = int(np.ceil(n_win / SPD))
PBLK = 12 if (a.precip_6h or a.precip_target == "era5") else SPD; n_pb = int(np.ceil(n_win / PBLK))   # precipitation accumulation block (6 h or 1 day) and the number of blocks
INST_EVERY = 12   # 6-h ERA5 instants at 1800-s steps; all episodes start on 6-h boundaries after a whole-day spin-up
n_in_day = np.bincount(np.arange(n_win) // PBLK, minlength=n_pb).astype(np.float32)
n_in_day_arr = jnp.asarray([float(int(v)) for v in n_in_day], dtype=jnp.float32)
TOA = a.olr_weight > 0 or a.swup_weight > 0; assert (not TOA) or PBLK == 12, "the top-of-atmosphere terms need the 6-h blocks (--precip-target era5 or --precip-6h)"
_A = np.zeros((int(np.ceil(n_pb / 4)), n_pb), np.float32)   # day-mean operator over the 6-h blocks (a last incomplete day is the mean of its blocks)
for _b in range(n_pb): _A[_b // 4, _b] = 1.0
A_day = jnp.asarray(_A / _A.sum(1, keepdims=True))
os.makedirs(a.run, exist_ok=True)
STATE = f"{a.run}/train_state.pkl"; LOG = f"{a.run}/train_log.jsonl"

episodes = sorted(os.path.dirname(e) for e in glob.glob(f"{a.episodes}/ep_*/meta.json"))
assert episodes, a.episodes
metas = {e: json.load(open(f"{e}/meta.json")) for e in episodes}
for e, m_ in metas.items():
    assert m_["max_window_days"] * SPD >= n_win, (e, "window longer than the stored targets")
ep_year = {e: int(metas[e]["start"][:4]) for e in episodes}      # the year whose model generated the episode (clock origin YEAR-01-01)
years = sorted(set(ep_year.values()))
print(f"[train] {len(episodes)} episodes over years {years}, window {n_win} steps ({n_win/SPD:.2f} d), {a.epochs} epoch(s)", flush=True)

def compose_cfg(year):
    flux = f"{T}/era5_sfcflux_forced/era5_sfcflux_forced_t63_{year}.nc"
    ov = [f"physics={a.physics}", "grid=echam_t63_l38_hybrid", "init=era5", "terrain=from_file", f"terrain.file={TERRAIN}",
          "forcing=from_file", f"forcing.file={BC}/forcing.nc", f"forcing.ozone_file={ROOT}/bc/t63_l38_ozone_pd.nc",
          "forcing.ozone_align=wrap_year", "run.sponge.levels=8", "run.time_step=30", f"+forcing.prescribed_surface_flux.file={flux}",
          "+forcing.prescribed_surface_flux.align=by_date_interp", "+physics.terms.rescu_convection.consistent_forcing=true",
          "+physics.terms.tte_tke_vertical_diffusion.prescribed_tphysac_mode=interior_off", "physics.terms.tte_tke_vertical_diffusion.couple_surface=true",
          "+physics.terms.tte_tke_vertical_diffusion.couple_surface_momentum_only=true", "+physics.terms.prescribed_surface_flux.momentum=false",
          *jcm_compat.start_overrides(year), "+sl_humidity_mass_fixer=true"] + [f"~physics.terms.{t_}" for t_ in os.environ.get("JCM_DROP_TERMS", "lott_miller_sso,hines_gwd").split(",") if t_]   # host terms removed (env JCM_DROP_TERMS; default = the 2026-10-05 fixed host)
    if a.interactive:   # 2026-11-11 interactive surface: drop every prescribed-flux override, couple the host surface fluxes as the interactive case does
        ov = [o for o in ov if "prescribed_surface_flux" not in o and "prescribed_tphysac_mode" not in o and "couple_surface" not in o]
        ov += ["+physics.terms.tte_tke_vertical_diffusion.couple_surface=true"] + ([] if a.interior_diffusion else ["+physics.terms.tte_tke_vertical_diffusion.prescribed_tphysac_mode=deposit_own"])
    ov += [o_ for o_ in a.extra_override.split(";") if o_]   # 2026-11-15 extra overrides (CMT term)
    if a.stop_grad:
        ov.append("+physics.stop_gradient_terms=[" + ",".join(a.stop_grad.split(",")) + "]")
    if a.super_weights: ov.append(f"physics.terms.rescu_convection.super_weights={a.super_weights}")   # curriculum seeding
    if a.cloud_weights: ov.append(f"physics.terms.rescu_convection.cloud_weights={a.cloud_weights}")
    if a.cloud_stop_grad: ov.append("+physics.terms.rescu_convection.cloud_outputs_stop_grad=true")   # 2026-10-25
    if a.cloud_net: ov.append(f"+physics.terms.rescu_convection.cloud_net={a.cloud_net}")   # 2026-10-30 no NN-cloud
    if a.qcqi_branch_weights: ov.append(f"+physics.terms.rescu_convection.qcqi_branch_weights={a.qcqi_branch_weights}")   # 2026-10-25 +q NN-cloud
    if a.cloud_qv_input: ov.append("+physics.terms.rescu_convection.cloud_qv_input=true")
    if a.norms: ov.append(f"physics.terms.rescu_convection.norms={a.norms}")
    if a.heat_top_mask: ov.append("+physics.terms.rescu_convection.heat_top_mask=true")
    if a.active_top_level >= 0: ov.append(f"+physics.terms.rescu_convection.active_top_level={a.active_top_level}")   # 2026-10-25
    if a.frozen_condensate_super: ov.append(f"+physics.terms.rescu_convection.frozen_condensate_super={a.frozen_condensate_super}")   # 2026-10-26
    if a.frozen_condensate_branch: ov.append(f"+physics.terms.rescu_convection.frozen_condensate_branch={a.frozen_condensate_branch}")
    if a.no_rectifiers: ov.append("+physics.terms.rescu_convection.rectifiers=false")   # 2026-10-26 fixers off
    if a.phase_t_ice > 0: ov.append(f"+physics.terms.rescu_convection.condensate_phase_by_t={a.phase_t_ice:g}")   # 2026-10-29 phase by T
    if a.phase_detach_t: ov.append("+physics.terms.rescu_convection.condensate_phase_detach_t=true")   # 2026-10-29 detached T in the phase
    if a.freeze_cloud: ov.append("+physics.terms.rescu_convection.cloud_net_detach=true")   # 2026-10-30 NN-cloud frozen
    if a.radii: ov.append(f"+physics.terms.rescu_convection.radii={a.radii}")   # 2026-10-30
    if a.max_in_cloud > 0: ov.append(f"+physics.terms.rrtmgp_radiation.params.max_in_cloud_condensate={a.max_in_cloud:g}")   # 2026-10-30 in-cloud cap
    if a.detach_condensate_input: ov.append("+physics.terms.rescu_convection.condensate_input_detach=true")   # 2026-10-30
    if a.radiation_interval > 0: ov.append(f"physics.terms.rrtmgp_radiation.params.radiation_interval={a.radiation_interval:g}")   # 2026-10-28 radiation cadence
    with initialize_config_dir(version_base=None, config_dir=f"{REPO}/jcm/config"):
        return compose(config_name="config", overrides=ov)

from jcm import runners
from jcm import checkpoint as jckpt

def use_jax_basis(model):
    """Share ONE jax-array spherical-harmonic basis across every grid object (2026-09-28): dinosaur stores the Legendre basis as
    numpy and rebuilds grid objects on the fly (dataclasses.replace), so each einsum call site captured its own 3 MB literal
    (~290 MB per unrolled step). Monkeypatch dinosaur's _make_basis with a content-keyed cache returning the same jax arrays,
    and drop the cached bases of the grid objects already built so they are rebuilt through it."""
    import hashlib
    import dinosaur.spherical_harmonic as _sh
    if not getattr(_sh, "_jcm_shared_basis_patched", False):
        _orig = _sh._make_basis; _cache = {}
        def _key(arr):
            if arr is None: return None
            a_ = np.ascontiguousarray(np.asarray(arr)); return (a_.shape, a_.dtype.str, hashlib.sha1(a_.tobytes()).hexdigest())
        def _shared_make_basis(f, p, w, as_jax_arrays=True):
            k = (_key(f), _key(p))
            if k not in _cache:
                _cache[k] = _orig(f, p, w, as_jax_arrays=True)
            b = _cache[k]
            return _sh._SphericalHarmonicBasis(f=b.f, p=b.p, w=w)
        _sh._make_basis = _shared_make_basis; _sh._jcm_shared_basis_patched = True; _sh._jcm_shared_basis_cache = _cache
    seen = set(); fixed = []
    def walk(obj, path, depth):
        if obj is None or depth > 5 or id(obj) in seen or isinstance(obj, (str, bytes, int, float, bool, np.ndarray, jax.Array)): return
        seen.add(id(obj))
        if hasattr(obj, "basis_as_jax_arrays"):
            try:
                object.__setattr__(obj, "basis_as_jax_arrays", True); obj.__dict__.pop("basis", None)
                # dinosaur's Grid wrapper keeps the implementation (with ITS cached numpy basis) under ``spherical_harmonics``
                obj.__dict__.pop("spherical_harmonics", None); fixed.append(path)
            except Exception: pass
            return
        items = []
        if isinstance(obj, dict): items = [(str(k), v) for k, v in obj.items()]
        elif isinstance(obj, (list, tuple)): items = [(str(i), v) for i, v in enumerate(obj)]
        elif hasattr(obj, "__dict__"): items = list(vars(obj).items())
        for k, v in items:
            if k.startswith("__"): continue
            walk(v, f"{path}.{k}", depth + 1)
    walk(model, "model", 0)
    print(f"[train] shared jax-array spherical-harmonic basis installed (dinosaur._make_basis patched); cached bases dropped on {len(fixed)} grid object(s)", flush=True)
cfg0 = compose_cfg(years[0])
runners.maybe_enable_compilation_cache(); runners.apply_constants_overrides(cfg0)
model = runners.build_model(cfg0)
model.bootstrap_state(None)                        # templates for the checkpoint restores
if a.basis_jax:
    use_jax_basis(model)
forcing_host = {}                                  # year -> host (numpy) ForcingData; put on the device per episode
def forcing_for_year(year):
    if year not in forcing_host:
        f = runners.build_forcing(compose_cfg(year), model.coords, dycore=model.dycore)
        f = jax.tree_util.tree_map(lambda x: np.asarray(x) if hasattr(x, "shape") else x, f)
        # ONE executable for leap and non-leap years (2026-10-09): the 6-hourly prescribed-flux leaves have 1460 entries in a
        # non-leap year and 1464 in a leap year, which made leap years a SECOND jit executable (two compiles, and the second
        # one's buffers + CUDA graphs no longer fit next to the first: the 10-07/10-09 OOMs). Pad the 1460-entry leaves to
        # 1464: fields repeat their last entry, the epoch-seconds time axis continues at its 6-h step, so beyond Dec 31 18Z
        # the padded values equal what by_date_interp's clamp gave before.
        def _pad(x):
            if isinstance(x, np.ndarray) and x.ndim >= 1 and x.shape[0] == 1460:
                if x.ndim == 1:
                    step = np.float64(x[-1]) - np.float64(x[-2])
                    return np.concatenate([x, (np.float64(x[-1]) + step * np.arange(1, 5)).astype(x.dtype)])
                return np.concatenate([x, np.repeat(x[-1:], 4, axis=0)])
            return x
        f = jax.tree_util.tree_map(_pad, f)
        forcing_host[year] = f
        print(f"[train] forcing for {year} built (6-hourly leaves padded to 1464 entries: one executable for all years)", flush=True)
    return forcing_host[year]
def start_days_of(year):
    return jnp.int32((dt.date(year, 1, 1) - dt.date(1970, 1, 1)).days)

H = model.coords.horizontal; nlon, nlat = H.nodal_shape; _, sin_lat = H.nodal_axes; lat_deg = np.rad2deg(np.arcsin(np.asarray(sin_lat)))
w_lat = jnp.asarray(np.cos(np.deg2rad(lat_deg)), dtype=jnp.float32); w_lat = w_lat / w_lat.mean()
w_loss = w_lat * (1.0 + a.tropic_weight * jnp.exp(-(jnp.asarray(lat_deg, dtype=jnp.float32) / 20.0) ** 2)); w_loss = w_loss / w_loss.mean()   # area weight x tropical emphasis
if a.sfc_wind_weight > 0:   # 2026-11-15 surface-wind term over open water
    _m = np.load(a.sea_mask); sea = np.asarray(_m["ocean_fraction"], dtype=np.float32); assert sea.shape == (nlon, nlat), (sea.shape, nlon, nlat)
    sea_w = jnp.asarray(sea) * w_lat[None, :]; sea_norm = jnp.sum(sea_w)
    print(f"[train] surface-wind term: weight {a.sfc_wind_weight}, open-water mask {a.sea_mask} (mean fraction {sea.mean():.3f}), lowest model level = index -1", flush=True)
else:
    sea_w = jnp.zeros((nlon, nlat), jnp.float32); sea_norm = jnp.float32(1.0)
vert = model.coords.vertical
dp = np.abs(np.diff(np.asarray(vert.a_boundaries) + np.asarray(vert.b_boundaries) * 1.0e5))
if dp[0] > dp[-1]:
    dp = dp[::-1]
p_mid = np.cumsum(dp) - 0.5 * dp; dp = np.where(p_mid < 100.0 * a.wind_top_hpa, 0.0, dp); w_lev = jnp.asarray(dp / dp.sum(), dtype=jnp.float32)   # wind loss top: --wind-top-hpa (2026-10-25; was 60 hPa fixed)
nlev = int(dp.shape[0])
dp_tq = np.where(p_mid < 100.0 * a.tq_top_hpa, 0.0, np.abs(np.diff(np.asarray(vert.a_boundaries) + np.asarray(vert.b_boundaries) * 1.0e5))[::-1] if (np.abs(np.diff(np.asarray(vert.a_boundaries) + np.asarray(vert.b_boundaries) * 1.0e5))[0] > np.abs(np.diff(np.asarray(vert.a_boundaries) + np.asarray(vert.b_boundaries) * 1.0e5))[-1]) else np.abs(np.diff(np.asarray(vert.a_boundaries) + np.asarray(vert.b_boundaries) * 1.0e5)))
w_lev_tq = jnp.asarray(dp_tq / dp_tq.sum(), dtype=jnp.float32)
_ah = np.asarray(vert.a_boundaries, dtype=np.float64); _bh = np.asarray(vert.b_boundaries, dtype=np.float64)
if np.abs(np.diff(_ah + _bh * 1.0e5))[0] > np.abs(np.diff(_ah + _bh * 1.0e5))[-1]: _ah = _ah[::-1]; _bh = _bh[::-1]   # same flip as dp above
a_mid = jnp.asarray(0.5 * (_ah[1:] + _ah[:-1]), dtype=jnp.float32)[:, None, None]; b_mid = jnp.asarray(0.5 * (_bh[1:] + _bh[:-1]), dtype=jnp.float32)[:, None, None]   # 2026-11-04 RH loss
from jcm.physics.convection.rescu.cam_saturation import vqsatd2 as _vqsatd2
def rel_hum(t, q, nps):   # RH = q / qsat(T, p), p = a + b * ps (ps = normalised surface pressure x 1e5 Pa)
    p = a_mid + b_mid * (nps[None] * 1.0e5)
    return q / _vqsatd2(t, p)[1]   # T/q loss: mass-weighted, levels with p_mid >= --tq-top-hpa (default 70 hPa; 2026-10-25)
TRAIN = nnx.All(nnx.Param, nnx.PathContains("net_params"))
graphdef, params, frozen, rest = nnx.split(model.physics, TRAIN, nnx.Param, ...)
n_train = sum(int(np.size(l)) for l in jax.tree_util.tree_leaves(params)); print(f"[train] trainable {n_train:,} scalars", flush=True)

def export_weights(tag, src=None):
    """Write the ResCu super/cloud nets in the deployed npz layout (PyTorch state_dict keys) for evaluation runs. src=None: the live weights, and with --ema-decay also the EMA weights under tag + "_ema"."""
    pure = jax.tree_util.tree_map(lambda v: np.asarray(v, np.float32), nnx.to_pure_dict(params if src is None else src))   # float32 also for the float64 EMA tree
    def find(t):
        if isinstance(t, dict) and "super" in t and "cloud" in t:
            return t
        if isinstance(t, dict):
            for v in t.values():
                r = find(v)
                if r is not None:
                    return r
        return None
    nets = find(pure); assert nets is not None, "could not locate super/cloud nets in the param tree"
    for name in nets:   # 2026-10-25: also qcqi_branch when the +q configuration is on
        np.savez(f"{a.run}/{name}_{tag}.npz", **{k: np.asarray(v) for k, v in nets[name].items()})
    def find_wind(t):   # 2026-11-26 (user: a du/dt, dv/dt net): the wind net of the rescu_wind term (physics_ext/rescu_wind.py), if that term is in the model
        if isinstance(t, dict) and "wind" in t and isinstance(t["wind"], dict) and "out_w" in t["wind"]:
            return t["wind"]
        if isinstance(t, dict):
            for v in t.values():
                r = find_wind(v)
                if r is not None:
                    return r
        return None
    wn = find_wind(pure)
    if wn is not None: np.savez(f"{a.run}/wind_{tag}.npz", **{k: np.asarray(v) for k, v in wn.items()})
    if src is None and a.ema_decay > 0: export_weights(tag + "_ema", ema_params)   # 2026-11-28 EMA weights next to the live ones
    return f"{a.run}/super_{tag}.npz", f"{a.run}/cloud_{tag}.npz"

# ---- resumable training state ----
def lr_factor(step):
    s_ = jnp.asarray(step, jnp.float32); f = jnp.minimum(1.0, (s_ + 1.0) / a.warmup_steps) if a.warmup_steps > 0 else jnp.float32(1.0)
    if a.decay_every > 0: f = f * 0.5 ** (jnp.maximum(s_ - a.decay_start, 0.0) / a.decay_every)
    return f
SCHED = a.warmup_steps > 0 or a.decay_every > 0
opt = optax.chain(optax.clip_by_global_norm(a.clip), optax.adam((lambda step: a.lr * lr_factor(step)) if SCHED else a.lr, b2=a.adam_b2, eps=a.adam_eps))
print(f"[train] freeze-cloud-weights {a.freeze_cloud_weights} (cloud net differentiable, weights fixed)", flush=True); print(f"[train] rescu flags: cloud-stop-grad {a.cloud_stop_grad} heat-top-mask {a.heat_top_mask} qcqi-branch {bool(a.qcqi_branch_weights)} cloud-qv-input {a.cloud_qv_input} norms {a.norms or 'default'} | T/q loss levels p_mid >= {a.tq_top_hpa:g} hPa ({int((dp_tq > 0).sum())} of {nlev}), wind loss p_mid >= {a.wind_top_hpa:g} hPa ({int((dp > 0).sum())}), active-top-level {a.active_top_level} | frozen condensate {bool(a.frozen_condensate_super)} | rectifiers {not a.no_rectifiers} | radiation interval {a.radiation_interval or 3600:g} s | phase T_ice {a.phase_t_ice or 'off'} detach-T {a.phase_detach_t} | freeze-cloud {a.freeze_cloud} | radii {a.radii or 'm2005'} | max in-cloud {a.max_in_cloud or 'code default 1e-2'} | detach condensate input {a.detach_condensate_input}", flush=True)
print(f"[train] optimiser: adam lr {a.lr:g} b2 {a.adam_b2} eps {a.adam_eps:g} clip {a.clip} episode-clip {a.episode_clip:g} episode-drop {a.episode_drop:g}" + (f" | schedule: warm-up {a.warmup_steps} steps, decay x0.5 per {a.decay_every} steps from step {a.decay_start}" if SCHED else " | constant lr"), flush=True)
print(f"[train] top-of-atmosphere terms: OLR weight {a.olr_weight:g} (6-h blocks), reflected SW weight {a.swup_weight:g} (daily means); each = area-weighted MSE / variance of the ERA5 field over the window", flush=True)
print(f"[train] wind-net learning rate: {a.wind_lr:g}" if a.wind_lr > 0 else "[train] wind-net learning rate: same as --lr", flush=True)
opt_state = opt.init(params); pos = 0; epoch = 0; step_count = 0
if os.path.exists(STATE):
    st = pickle.load(open(STATE, "rb"))
    params = jax.tree_util.tree_map(jnp.asarray, st["params"]); opt_state = jax.tree_util.tree_map(lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x, st["opt_state"])
    pos, epoch, step_count = st["pos"], st["epoch"], st["step_count"]
    print(f"[train] resumed: epoch {epoch} pos {pos} steps {step_count}", flush=True)
ema_params = None; ema_n = 0   # 2026-11-28 EMA of the trainable weights (--ema-decay)
if a.ema_decay > 0:
    assert a.ema_decay < 1.0, "--ema-decay must be below 1"
    if os.path.exists(STATE) and "ema_params" in st: ema_params = jax.tree_util.tree_map(lambda v: np.asarray(v, np.float64), st["ema_params"]); ema_n = int(st["ema_n"])
    else: ema_params = jax.tree_util.tree_map(lambda v: np.array(v, np.float64), params)   # a new run, or a resumed state saved without an EMA: the average starts at the current weights
    print(f"[train] EMA of the trainable weights: decay {a.ema_decay:g}, used as min(decay, (1 + n) / (10 + n)); {ema_n} EMA updates so far; exports carry the tag suffix _ema", flush=True)
else: print("[train] EMA of the trainable weights: off", flush=True)
def ema_step(e, p, d):   # on the host, float64
    return jax.tree_util.tree_map(lambda e_, p_: e_ - (1.0 - d) * (e_ - np.asarray(p_, np.float64)), e, p)
def save_state():
    tmp = STATE + ".tmp"
    pickle.dump(dict(params=jax.tree_util.tree_map(np.asarray, params), opt_state=jax.tree_util.tree_map(lambda x: np.asarray(x) if hasattr(x, "shape") else x, opt_state),
                     pos=pos, epoch=epoch, step_count=step_count, window_steps=n_win, lr=a.lr, wind_weight=a.wind_weight, gmean_weight=a.gmean_weight,
                     **(dict(ema_params=jax.tree_util.tree_map(np.asarray, ema_params), ema_n=ema_n, ema_decay=a.ema_decay) if a.ema_decay > 0 else {})), open(tmp, "wb"))
    os.replace(tmp, STATE)

# ---- top-of-atmosphere radiation terms (2026-11-23) ----
def toa_terms(tacc, O_obs, S_obs):
    """tacc (2, n_pb, nlon, nlat) = model 6-h block means of OLR and reflected SW (W/m2); O_obs, S_obs (n_pb, nlon, nlat) = ERA5.
    Returns (OLR term on the 6-h blocks, reflected-SW term on daily means), each = area-weighted MSE / variance of the ERA5 field over the window."""
    Wt = jnp.broadcast_to(w_lat[None, None, :], O_obs.shape); om = jnp.sum(O_obs * Wt) / jnp.sum(Wt)
    lolr = jnp.mean(jnp.square(tacc[0] - O_obs) * Wt) / (jnp.mean(jnp.square(O_obs - om) * Wt) + 1e-6)
    md = jnp.einsum("db,bxy->dxy", A_day, tacc[1]); od = jnp.einsum("db,bxy->dxy", A_day, S_obs); Wd = jnp.broadcast_to(w_lat[None, None, :], od.shape); sm = jnp.sum(od * Wd) / jnp.sum(Wd)
    lsw = jnp.mean(jnp.square(md - od) * Wd) / (jnp.mean(jnp.square(od - sm) * Wd) + 1e-6)
    return lolr, lsw
# ---- the differentiable window: one jitted function for all years ----
group = a.group if a.group > 0 else n_win
assert n_win % group == 0, (n_win, group)
assert a.free_steps == 0 or (a.scan_groups and a.free_steps % group == 0 and 0 < a.free_steps < n_win and group % INST_EVERY == 0), ('--free-steps needs --scan-groups and a multiple of --group below the window', a.free_steps, group, n_win)
def make_loss(group):
  def loss(prm, forcing, start_days, x, c, P_obs, OBS):
      model.physics = nnx.merge(graphdef, prm, frozen, rest)
      jcm_compat.set_start(model, jdt.Datetime(delta=jdt.Timedelta(days=start_days, seconds=jnp.int32(0))))   # the episode year's clock origin
      step = jcm_compat.make_step(model, forcing)
      if a.jit_step:
          step = jax.jit(step)
      scan_form = a.scan_groups and group % INST_EVERY == 0 and n_win // group > 1
      def body(carry, i, k_static):
          # i = absolute step (python int in the unrolled form, traced in the scan form); k_static = step within the group (python int)
          x, c, pacc, lu, n_u, lT, lq, lrh, lus, tacc = carry
          x2, c2 = step(x, c)
          precip = c2["rescu"].precip.reshape(nlon, nlat) * 86400.0
          d_ = i // PBLK
          pacc = pacc.at[d_].add(precip / n_in_day_arr[d_])
          if TOA: _rd = c2["radiation"]; tacc = tacc.at[:, d_].add(jnp.stack([_rd.toa_lw_up.reshape(nlon, nlat), _rd.toa_sw_up.reshape(nlon, nlat)]) / n_in_day_arr[d_])   # held between the 2-hourly radiation calls
          is_inst = ((k_static + 1) % INST_EVERY == 0) if scan_form else ((i + 1) % INST_EVERY == 0)
          if is_inst:
              k = (i + 1) // INST_EVERY - 1
              ps = model.dycore.to_physics_state(x2)
              du = ps.u_wind - OBS["u"][k]; dv = ps.v_wind - OBS["v"][k]
              lu = lu + jnp.sum(w_lev * jnp.mean((jnp.square(du) + jnp.square(dv)) * w_lat[None, None, :], axis=(1, 2)))
              lus = lus + jnp.sum((jnp.square(du[-1]) + jnp.square(dv[-1])) * sea_w) / sea_norm   # lowest level, open water (2026-11-15)
              dT = ps.temperature - OBS["T"][k]; dq = (ps.specific_humidity - OBS["q"][k]) * 1.0e3
              lT = lT + jnp.sum(w_lev_tq * jnp.mean(jnp.square(dT) * w_lat[None, None, :], axis=(1, 2)))
              lq = lq + jnp.sum(w_lev_tq * jnp.mean(jnp.square(dq) * w_lat[None, None, :], axis=(1, 2)))
              if a.rh_weight > 0:   # 2026-11-04 RH term (ERA5 RH from the ERA5 T, q on the model's pressure at the instant)
                  drh = rel_hum(ps.temperature, ps.specific_humidity, ps.normalized_surface_pressure) - rel_hum(OBS["T"][k], OBS["q"][k], ps.normalized_surface_pressure)
                  lrh = lrh + jnp.sum(w_lev_tq * jnp.mean(jnp.square(drh) * w_lat[None, None, :], axis=(1, 2)))
              n_u = n_u + 1.0
          return (x2, c2, pacc, lu, n_u, lT, lq, lrh, lus, tacc), None
      def run_group(carry, j0):
          for k in range(group):
              carry, _ = jax.checkpoint(lambda cc, ii=j0 + k, kk=k: body(cc, ii, kk))(carry)
          return carry
      def run_group_free(carry, j0):   # same steps, no checkpoints (nothing is differentiated here)
          for k in range(group):
              carry, _ = body(carry, j0 + k, k)
          return carry
      carry = (x, c, jnp.zeros((n_pb, nlon, nlat), jnp.float32), jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), jnp.zeros((2, n_pb, nlon, nlat) if TOA else (2, 1, 1, 1), jnp.float32))
      if scan_form:
          # one compiled group, scanned: the checkpoint-inside-scan form (re-tested 2026-09-28 now that NaN = executable lottery)
          if a.free_steps > 0:   # 2026-11-19: no-gradient lead-in, then the differentiated tail
              carry, _ = jax.lax.scan(lambda cc, j: (run_group_free(cc, j * group), None), carry, jnp.arange(a.free_steps // group))
              carry = jax.tree_util.tree_map(jax.lax.stop_gradient, carry)
              carry, _ = jax.lax.scan(lambda cc, j: (jax.checkpoint(lambda c_: run_group(c_, j * group))(cc), None), carry, jnp.arange(a.free_steps // group, n_win // group))
          else:
              carry, _ = jax.lax.scan(lambda cc, j: (jax.checkpoint(lambda c_: run_group(c_, j * group))(cc), None), carry, jnp.arange(n_win // group))
      else:
          for j in range(n_win // group):
              carry = jax.checkpoint(lambda cc, jj=j * group: run_group(cc, jj))(carry) if n_win // group > 1 else run_group(carry, j * group)
      (x2, c2, pacc, lu, n_u, lT, lq, lrh, lus, tacc) = carry
      lolr, lsw = toa_terms(tacc, OBS["olr"], OBS["swup"]) if TOA else (jnp.float32(0.0), jnp.float32(0.0))
      if a.precip_space == "linear":
          _W = jnp.broadcast_to(w_loss[None, None, :], P_obs.shape); _om = jnp.sum(P_obs * _W) / jnp.sum(_W)
          lp = jnp.mean(jnp.square(pacc - P_obs) * _W) / (jnp.mean(jnp.square(P_obs - _om) * _W) + 1e-6)
      else:
          lp = jnp.mean(jnp.square(jnp.sqrt(pacc + 0.1) - jnp.sqrt(P_obs + 0.1)) * w_loss[None, None, :])
      extra = jnp.float32(0.0)      # position terms kept OUT of the logged precip term so logs stay comparable
      if a.smooth_weight > 0:
          def smooth(f):
              k = jnp.asarray([1., 4., 6., 4., 1.]) / 16.0
              for _ in range(a.smooth_passes):
                  f = sum(k[i] * jnp.roll(f, i - 2, axis=-2) for i in range(5))                       # along longitude (periodic)
                  fp = jnp.pad(f, ((0, 0), (0, 0), (2, 2)), mode="edge")
                  f = sum(k[i] * fp[..., i:i + f.shape[-1]] for i in range(5))                       # along latitude (edge)
              return f
          extra = extra + a.smooth_weight * jnp.mean(jnp.square(jnp.sqrt(smooth(pacc) + 0.1) - jnp.sqrt(smooth(P_obs) + 0.1)) * w_loss[None, None, :])
      if a.corr_weight > 0:
          trop = (jnp.abs(jnp.asarray(lat_deg)) < 20.0).astype(jnp.float32) * w_lat
          def pcorr(x, y):
              wt = trop[None, None, :]; n = jnp.sum(wt) * x.shape[0] * x.shape[1]
              xm = jnp.sum(x * wt) / n; ym = jnp.sum(y * wt) / n
              xa = (x - xm) * jnp.sqrt(wt); ya = (y - ym) * jnp.sqrt(wt)
              return jnp.sum(xa * ya) / jnp.sqrt(jnp.sum(xa * xa) * jnp.sum(ya * ya) + 1e-6)
          extra = extra + a.corr_weight * (1.0 - pcorr(jnp.sqrt(pacc + 0.1), jnp.sqrt(P_obs + 0.1)))
      lu = lu / jnp.maximum(n_u, 1.0); lT = lT / jnp.maximum(n_u, 1.0); lq = lq / jnp.maximum(n_u, 1.0); lrh = lrh / jnp.maximum(n_u, 1.0); lus = lus / jnp.maximum(n_u, 1.0); gm = jnp.mean(pacc * w_lat[None, None, :]); gm_obs = jnp.mean(P_obs * w_lat[None, None, :])
      lg = jnp.square(gm - gm_obs)
      return a.precip_weight * lp + extra + a.wind_weight * lu + a.gmean_weight * lg + a.T_weight * lT + a.q_weight * lq + a.rh_weight * lrh + a.sfc_wind_weight * lus + a.olr_weight * lolr + a.swup_weight * lsw, (lp, lu, gm, lT, lq, lrh, lus, lolr, lsw)
  return loss
vg = jax.jit(jax.value_and_grad(make_loss(group), has_aux=True))
# NaN gradients are a property of the compiled executable, not of the data (2026-09-28: two group forms fail on independent
# subsets of the same episodes) -> a second executable with a different group form rescues most NaN steps
alt_group = a.alt_group
if alt_group < 0:
    alt_group = 4 if (n_win % 4 == 0 and group != 4) else (n_win // 2 if (n_win % 2 == 0 and group != n_win // 2 and n_win > 1) else 0)
vg_alt = None
if alt_group > 0:
    assert n_win % alt_group == 0 and alt_group != group, (n_win, group, alt_group)
    vg_alt = jax.jit(jax.value_and_grad(make_loss(alt_group), has_aux=True))
    print(f"[train] alternate executable: group {alt_group} (main group {group}); scan-groups {a.scan_groups}", flush=True)

# ---- multi-GPU batch (shard_map version, 2026-09-28): one episode per device, gradient = weighted sum over the finite
# episodes computed ON the devices (psum); the pmap version re-traced on every call (34 s per 2-step call) ----
from jax.sharding import Mesh, PartitionSpec as P
devs = jax.local_devices(); N_DEV = a.devices if a.devices > 0 else len(devs); devs = devs[:N_DEV]
mesh = Mesh(np.array(devs), ("d",))
def make_batched(group_):
    loss_fn = make_loss(group_)
    def per_device(prm, forcing, start_days, x, c, P_obs, OBS, wt):
        first = lambda t: jax.tree_util.tree_map(lambda v: v[0], t)          # this device's block has a leading axis of length 1
        (lv, (lp, lu, gm, lT, lq, lrh, lus, lolr, lsw)), g = jax.value_and_grad(loss_fn, has_aux=True)(prm, forcing, start_days, first(x), first(c), P_obs[0], first(OBS))
        gn = optax.global_norm(g)
        fin = jnp.isfinite(lv) & jnp.isfinite(gn)
        if a.episode_drop > 0: fin = fin & (gn <= a.episode_drop)               # hard drop: chaotic-gradient episodes contribute nothing (raw gn still logged)
        w = wt[0] * fin.astype(jnp.float32)
        if a.episode_clip > 0:                                                   # per-episode clip BEFORE the mean (raw gn kept for the log)
            esc = jnp.minimum(1.0, a.episode_clip / (gn + 1e-12))
            g = jax.tree_util.tree_map(lambda v: v * esc, g)
        g_sum = jax.tree_util.tree_map(lambda v: jax.lax.psum(jnp.where(fin, v, 0.0) * w, "d"), g)
        w_sum = jax.lax.psum(w, "d")
        stats = jnp.stack([lv, lp, lu, gm, gn, fin.astype(jnp.float32), lT, lq, lrh, lus, lolr, lsw])[None]
        return g_sum, w_sum, stats
    sm = jax.shard_map(per_device, mesh=mesh, in_specs=(P(), P(), P(), P("d"), P("d"), P("d"), P("d"), P("d")), out_specs=(P(), P(), P("d")), check_vma=False)
    return jax.jit(sm)
vg_b = make_batched(group)
vg_alt_b = make_batched(alt_group) if alt_group > 0 else None
@jax.jit
def combine(g1, w1, g2, w2):
    return jax.tree_util.tree_map(lambda a_, b_: (a_ + b_) / jnp.maximum(w1 + w2, 1e-6), g1, g2)
@jax.jit
def scale(g1, w1):
    return jax.tree_util.tree_map(lambda a_: a_ / jnp.maximum(w1, 1e-6), g1)
print(f"[train] batch = {N_DEV} episode(s) x {a.accum} sub-batch(es) per optimiser step on devices {[d.id for d in devs]} (shard_map)", flush=True)
# the gradient comes back REPLICATED over the mesh (NamedSharding); after opt.update the params carry that sharding, which differs
# from the single-device sharding of the first call -> jit recompiled every step (2-step call 130 s; found 17:40). Keep params and
# the optimiser state on one fixed replicated sharding from the start so every call sees the same input shardings.
from jax.sharding import NamedSharding
REPL = NamedSharding(mesh, P())
params = jax.device_put(params, REPL); opt_state = jax.device_put(opt_state, REPL)
def stack_tree(trees):
    return jax.tree_util.tree_map(lambda *v: jnp.stack([jnp.asarray(t) for t in v]), *trees)

def episode_inputs(ep):
    year = ep_year[ep]
    jcm_compat.load_episode(model, f"{ep}/state.ckpt", year); x, c = model.dycore_state, model.physics_carry
    tg = np.load(f"{ep}/targets.npz")
    P_obs = jnp.asarray(np.load(f"{ep}/targets6h_era5.npz")["pr6h"][:n_pb]) if a.precip_target == "era5" else jnp.asarray(np.load(f"{ep}/targets6h.npz")["imerg6h"][:n_pb]) if a.precip_6h else jnp.asarray(tg["imerg"][:n_days]); n_i = n_win // INST_EVERY
    OBS = {k_: jnp.asarray(tg[k_][:n_i]) for k_ in ("u", "v")}
    OBS["T"] = jnp.asarray(tg["T"][:n_i]) if "T" in tg.files else jnp.zeros_like(OBS["u"]); OBS["q"] = jnp.asarray(tg["q"][:n_i]) if "q" in tg.files else jnp.zeros_like(OBS["u"])
    assert (a.T_weight == 0 and a.q_weight == 0) or "T" in tg.files, f"{ep}: no T/q targets (regenerate the episodes)"
    if TOA:
        _tt = np.load(f"{ep}/targets6h_era5_toa.npz"); assert _tt["olr6h"].shape[0] >= n_pb, (ep, "window longer than the stored top-of-atmosphere targets")
        OBS["olr"] = jnp.asarray(_tt["olr6h"][:n_pb]); OBS["swup"] = jnp.asarray(_tt["swup6h"][:n_pb])
    inst_steps = [int(v) for v in tg["inst_steps"]]
    assert inst_steps[: n_win // INST_EVERY] == [INST_EVERY * (k + 1) for k in range(n_win // INST_EVERY)], (ep, inst_steps)
    forcing = jax.tree_util.tree_map(lambda v: jnp.asarray(v) if isinstance(v, np.ndarray) else v, forcing_for_year(year))
    return forcing, start_days_of(year), x, c, P_obs, OBS

def epoch_order(epoch_):
    """Episodes grouped by year (years shuffled, episodes shuffled within a year): one forcing on the device at a time."""
    rng_ = np.random.default_rng(a.seed + epoch_); ys = list(years); rng_.shuffle(ys); out = []
    if a.year_cycle > 0:   # 2026-11-04 (user): blocks of a.year_cycle episodes per year, blocks cycling through the years
        pools = {}
        for y in ys:
            idx = [i for i, e in enumerate(episodes) if ep_year[e] == y]; rng_.shuffle(idx); pools[y] = idx
        while any(pools.values()):
            for y in ys:
                out += pools[y][:a.year_cycle]; pools[y] = pools[y][a.year_cycle:]
        return out
    for y in ys:
        idx = [i for i, e in enumerate(episodes) if ep_year[e] == y]; rng_.shuffle(idx); out += idx
    return out
order = epoch_order(epoch)
done_here = 0
while epoch < a.epochs:
    while pos < len(order):
        t0 = time.time()
        # the batch: a.accum sub-batches of up to N_DEV episodes of the SAME year (epoch_order groups by year), each padded to N_DEV
        # by repeating its last episode; the gradients of all sub-batches are summed (weights 1/0) and averaged once below.
        year0 = ep_year[episodes[order[pos]]]; batch = []; weights_b = []; g_sum = None; w_sum = None; st_all = []; t_load = 0.0; t_stack = 0.0; t_grad = 0.0
        p_ = pos
        for sub in range(a.accum):
            sb = []
            while p_ + len(sb) < len(order) and len(sb) < N_DEV and ep_year[episodes[order[p_ + len(sb)]]] == year0:
                sb.append(episodes[order[p_ + len(sb)]])
            if not sb:
                break
            p_ += len(sb); n_sb = len(sb); w_sb = np.array([1.0] * n_sb + [0.0] * (N_DEV - n_sb), dtype=np.float32); sb = sb + [sb[-1]] * (N_DEV - n_sb)
            t_l = time.time(); ins = [episode_inputs(e) for e in sb]; t_load += time.time() - t_l
            forcing, start_days = ins[0][0], ins[0][1]
            t_s = time.time(); xb, cb, Pb, Ob = (stack_tree([i_[k] for i_ in ins]) for k in (2, 3, 4, 5)); jax.block_until_ready(xb); t_stack += time.time() - t_s
            wt = jnp.asarray(w_sb)
            t_a = time.time(); g1, w1, st1 = vg_b(params, forcing, start_days, xb, cb, Pb, Ob, wt); jax.block_until_ready(w1); t_grad += time.time() - t_a
            print(f"[timing]   gradient call {time.time() - t_a:.1f}s (sub-batch {sub + 1}/{a.accum}, {n_sb} episode(s))", flush=True)
            g_sum, w_sum = (g1, w1) if g_sum is None else (jax.tree_util.tree_map(lambda a_, b_: a_ + b_, g_sum, g1), w_sum + w1)   # SUMS; scale(g_sum, w_sum) below averages over the finite episodes
            st_all.append(np.array(st1)[:n_sb]); batch += sb[:n_sb]; weights_b += [1.0] * n_sb
        n_real = len(batch); weights_b = np.array(weights_b, dtype=np.float32); st = np.concatenate(st_all, axis=0)
        fin = np.array(st[:, 5] > 0.5); src = ["main"] * n_real; attempt = 0; t_b = time.time(); t_d = t_b
        if (not fin[: n_real].all()) and vg_alt_b is not None and a.accum == 1:
            wt2 = jnp.asarray(weights_b * (~fin).astype(np.float32))      # only the episodes the main executable failed on
            t1 = time.time(); g2, w2, st2 = vg_alt_b(params, forcing, start_days, xb, cb, Pb, Ob, wt2); jax.block_until_ready(w2); st2 = np.array(st2); attempt = 1
            resc = 0
            for i in range(n_real):
                if not fin[i] and st2[i, 5] > 0.5:
                    fin[i] = True; src[i] = "alt"; st[i] = st2[i]; resc += 1
            g_sum, w_sum = combine(g_sum, w_sum, g2, w2), w_sum + w2
            print(f"[train]   NaN on {int((~fin[:n_real]).sum()) + resc} episode(s) -> alternate executable rescued {resc} ({time.time()-t1:.0f}s)", flush=True)
            t_d = time.time()
        use = weights_b * fin.astype(np.float32); n_ok = float(use.sum())
        finite = n_ok > 0
        if finite:
            grads = g_sum if attempt else scale(g_sum, w_sum)
            gn = float(optax.global_norm(grads))
        else:
            gn = float("nan")
        lv, lp_, lu_, gm_, gn_, lT_, lq_, lrh_ = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 4], st[:, 6], st[:, 7], st[:, 8]; lus_ = st[:, 9]; lolr_, lsw_ = st[:, 10], st[:, 11]
        per_ep = [dict(episode=os.path.basename(batch[i]), loss=float(lv[i]), precip=float(lp_[i]), wind=float(lu_[i]), gmean=float(gm_[i]), grad_norm=float(gn_[i]), finite=bool(fin[i]), dropped=bool((not fin[i]) and np.isfinite(gn_[i]) and a.episode_drop > 0 and gn_[i] > a.episode_drop), executable=src[i], T=float(lT_[i]), q=float(lq_[i]), rh=float(lrh_[i]), sfc_wind=float(lus_[i]), olr=float(lolr_[i]), swup=float(lsw_[i])) for i in range(n_real)]
        lp = float(np.mean([r["precip"] for r in per_ep])); lu = float(np.mean([r["wind"] for r in per_ep])); gm = float(np.mean([r["gmean"] for r in per_ep])); loss_v = float(np.mean([r["loss"] for r in per_ep])); lT = float(np.mean([r["T"] for r in per_ep])); lq = float(np.mean([r["q"] for r in per_ep])); lrh = float(np.mean([r["rh"] for r in per_ep])); lus = float(np.mean([r["sfc_wind"] for r in per_ep])); lolr = float(np.mean([r["olr"] for r in per_ep])); lsw = float(np.mean([r["swup"] for r in per_ep]))
        rec = dict(time=dt.datetime.now().isoformat(), epoch=int(epoch), pos=int(pos), step=int(step_count), batch=per_ep, n_batch=n_real, n_finite=int(use.sum()), loss=loss_v, precip=lp,
                   wind=lu, gmean=gm, T=lT, q=lq, rh=lrh, sfc_wind=lus, olr=lolr, swup=lsw, grad_norm=gn, finite=finite, attempts=attempt + 1, seconds=round(time.time() - t0, 1))
        t_e = time.time()
        if finite:
            updates, opt_state = opt.update(grads, opt_state, params)
            if a.freeze_cloud or a.freeze_cloud_weights:   # 2026-11-17: also the weights-only freeze; 2026-10-30: frozen NN-cloud (Adam momentum from the seed cannot move it either); the cloud net lives under a 'cloud' key of net_params
                _is_cloud = lambda path: any(str(getattr(k, "key", getattr(k, "name", k))) == "cloud" for k in path)
                _n_cloud = sum(1 for path, _ in jax.tree_util.tree_leaves_with_path(updates) if _is_cloud(path))
                if _n_cloud == 0: raise RuntimeError("--freeze-cloud / --freeze-cloud-weights: no 'cloud' leaves found in the update tree")
                updates = jax.tree_util.tree_map_with_path(lambda path, v: jnp.zeros_like(v) if _is_cloud(path) else v, updates)
            if a.wind_lr > 0:   # 2026-11-26: the wind net at its own learning rate (see --wind-lr)
                _is_wind = lambda path: any(str(getattr(k, "key", getattr(k, "name", k))) == "wind" for k in path)
                _n_wind = sum(1 for path, _ in jax.tree_util.tree_leaves_with_path(updates) if _is_wind(path))
                if _n_wind == 0: raise RuntimeError("--wind-lr: no 'wind' leaves found in the update tree (is the rescu_wind term in the model?)")
                updates = jax.tree_util.tree_map_with_path(lambda path, v: v * (a.wind_lr / a.lr) if _is_wind(path) else v, updates)
                if step_count == 0: print(f"[train] wind-lr {a.wind_lr:g}: the updates of {_n_wind} wind-net leaves are multiplied by {a.wind_lr / a.lr:g}", flush=True)
            params = optax.apply_updates(params, updates)
            params = jax.device_put(params, REPL); opt_state = jax.device_put(opt_state, REPL); jax.block_until_ready(params); step_count += 1
            if a.ema_decay > 0:   # 2026-11-28: the EMA follows the live weights after every optimiser step
                ema_n += 1; d_ema = min(a.ema_decay, (1.0 + ema_n) / (10.0 + ema_n)); ema_params = ema_step(ema_params, params, d_ema); rec["ema_decay_used"] = float(d_ema)
        else:
            rec["skipped"] = True
        t_f = time.time(); pos += n_real; save_state(); open(LOG, "a").write(json.dumps(rec) + "\n")
        print(f"[timing] load {t_load:.1f}s | stack {t_stack:.1f}s | grad+norms {t_grad:.1f}s | mean-grad {t_e - t_d:.1f}s | update {t_f - t_e:.1f}s | save+log {time.time() - t_f:.1f}s", flush=True)
        print(f"[train] ep{epoch} {pos}/{len(order)} batch {n_real} ({int(use.sum())} finite, {sum(1 for r_ in per_ep if r_['dropped'])} dropped) {os.path.basename(batch[0])}.. loss {loss_v:.4f} (P {lp:.4f} U {lu:.1f} Us {lus:.2f} T {lT:.2f} q {lq:.2f} rh {lrh:.4f} olr {lolr:.4f} sw {lsw:.4f} gm {gm:.2f}) gnorm {gn:.2e} lr {a.lr * float(lr_factor(step_count - 1)):.1e} finite {finite} {rec['seconds']}s", flush=True)
        if a.export_every > 0:   # 2026-11-02 fraction-of-epoch exports (user: checkpoint save every 1/8 training; 1-yr daily-PDF runs at every 1/4)
            L_ = len(order); prev_ = pos - n_real
            for k_ in range(1, a.export_every):
                thr_ = -(-L_ * k_ // a.export_every)
                if prev_ < thr_ <= pos: export_weights(f"epoch{epoch + 1}_{k_}of{a.export_every}"); print(f"[train] fraction {k_}/{a.export_every} of epoch {epoch + 1} reached (pos {pos}/{L_}), weights exported epoch{epoch + 1}_{k_}of{a.export_every}", flush=True)
        done_here += 1
        if a.max_steps and done_here >= a.max_steps:
            export_weights("latest"); print("[train] max-steps reached, state saved, weights exported (latest); resume with the same command", flush=True); sys.exit(0)
    epoch += 1; pos = 0; order = epoch_order(epoch); save_state()
    export_weights(f"epoch{epoch}"); print(f"[train] epoch {epoch} done, weights exported", flush=True)
export_weights("latest")
print("TRAIN DONE", flush=True)

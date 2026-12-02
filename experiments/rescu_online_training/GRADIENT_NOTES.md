# Where the multi-day gradient needed help

Notes for the JCM developers on the online training of the ResCu convection and cloud networks inside JCM.
They are a map of the places where the reverse pass gave trouble, not a proposal for how to fix them.
Nothing here is tidy; several items are work-arounds.

## How to read this branch

The branch is upstream `dev` at `5138e4c2` (v3.1.0) plus five commits.

1. `Gradient fix 1: per-term stop_gradient_terms in ComposablePhysics`. **The only change inside `jcm/` that the
   gradient really needed.** It exists because of the Hines term (B1).
2. `Option, not a fix: the in-cloud condensate cap as a radiation parameter`. Tried once, default unchanged, not
   used in the current runs.
3. `Diagnostic switch, not a fix: mask_gradient_in_cloud in RRTMGPRadiation`. A test of #973 that came out in
   upstream's favour; not used in training.
4. The ResCu / NN-cloud port and its host options. Not a gradient fix; kept so that the tree is the one we
   actually train with (after it `jcm/` is byte-identical to the running 4-day training).
5. This folder: the trainer exactly as run (`train_online_4day.py`), the three physics terms that live outside
   the package (`physics_ext/`) and the command of the running job (`run_command_4day_window.txt`).

`git diff 5138e4c2 HEAD~2` shows commits 1 to 3 alone (82 lines added, 21 removed, in 6 files).

So very little was changed in the model. What makes the multi-day gradient usable today is done outside it: the
Hines term is left out, and the training loop checkpoints, clips and drops (section C). **Section B lists the
problems that are still open in the model itself**; those are the places a broader fix would go.

Training set-up: T63, 38 levels, 30-minute step, float32, reverse mode through the dycore and the full physics
including RRTMGP (called every 4 steps). Windows of 1, then 2, then 4 days (48, 96, 192 steps). Three A100
80 GB cards, one case per card. The running job: `JCM_DROP_TERMS=hines_gwd`, `JCM_RRTMGP_COL_CHUNKS=8`,
no `--stop-grad`, no `--max-in-cloud` (default cap), `--alt-group 0`. Last tested on this base (v3.1.0); nothing
here has been re-checked on a newer `dev`.

## A. Changes inside `jcm/` related to the gradient

| # | What | Where | Status |
|---|---|---|---|
| 1 | `ComposablePhysics(stop_gradient_terms=[...])`: cut the gradient of one named term, forward unchanged | `jcm/physics/composable_physics.py` lines 113, 281, 884 to 924; `jcm/runners.py` (one line) | Needed whenever Hines is in the model (B1). Used earlier for `rrtmgp_radiation` to save memory. The running 4-day job removes Hines instead and uses no stop-gradient. |
| 2 | Cap of the in-cloud condensate as a parameter, `RadiationParameters.max_in_cloud_condensate` | `radiation_types.py` 126; `mcica.py` `in_cloud_condensate(cap=)`; `cloud_optics.py` 989, 1059; `rrtmgp.py` 867 to 881, 1997 | An option, default = the existing 1e-2 guard. In-cloud water is grid mean divided by cloud fraction, so a small NN cloud fraction makes it and its derivative large. A cap of 5e-3 was tried on 30 Oct 2026 and did not rescue the exploding cases. Not used now. |
| 3 | `RRTMGPRadiation(mask_gradient_in_cloud=False)` | `rrtmgp.py` 1532, 1713, 1976 | A diagnostic. We suspected the #973 surrogate of changing the forward result after the v3.1 merge. It does not: with the switch off a 5-day run matches the default to two decimals. The 3 W/m2 change we saw came from the deliberate cloud-optics changes between `7bc3db79` and `5138e4c2`. The comment next to the switch still states the disproved hypothesis. |
| 4 | Smooth surrogate for the cube root of the buoyancy in the open-water free-convection term | `surface_layer.py` 83, 428 | Upstream's own #1203, cherry-picked. Listed because the infinite slope at neutral is a gradient hazard. |
| 5 | `prescribed_tphysac_mode` (`deposit_own`, `interior_off`) and `couple_surface_momentum_only` in the TTE-TKE diffusion | `vertical_diffusion.py` 206 to 213, 404, 753, 1260 to 1300 | Host configurations used while looking for a NaN gradient (B4). The final runs use the default interior diffusion. |

Point to check in item 1: a first version detached the whole diagnostics dictionary that the term returns. That
also zeroed the gradient of entries the term only forwards (here the precipitation carried by the ResCu term past
radiation). The present version detaches only what the term itself produced and passes the rest straight through
(lines 896 to 921).

## B. Where the reverse pass fails or grows (open in the model)

1. **Hines gravity-wave drag (`hines_gwd`).** In the full model the gradient is NaN on every case, with a finite
   loss, although the term's own unit tests pass (v3.1.0, 13 Nov 2026; the same on 2 Oct 2026 on the older tree).
   With `stop_gradient_terms=[hines_gwd]` the same three updates are finite and the losses are identical to the
   NaN run, so only the Hines adjoint is at fault. The 4-day runs remove the term (`JCM_DROP_TERMS=hines_gwd`).
2. **`jax.checkpoint` inside a `lax.scan` body gave NaN gradients** (jax 0.11.1). Work-around in the trainer:
   python-unrolled steps with a checkpoint per step inside a group of 12 steps, then a scan over checkpointed
   groups (`train_online_4day.py` lines 21, 383 to 400).
3. **The NaN can depend on the compiled form.** The same case and weights gave a NaN gradient with one group
   size and a finite one with another. The trainer can recompute failed cases with a second executable
   (`--alt-group`, lines 94, 536 to 548). It is off in the 4-day runs because of compile time.
4. **Interactive surface with interior diffusion, 1-day window, older tree:** 12 of 12 cases NaN at the first
   update with a finite loss. Finite at 6-hour windows in all four host variants tried (surface gradient cut,
   diffusion gradient cut, `deposit_own`, reference), so the short-window probes did not locate it. It did not
   come back on v3.1.
5. **Growth with window length.** Raw gradient norm of one case, median over kept cases: about 2e2 at 1 day,
   about 5e4 at 2 days, about 1e12 at 4 days. Non-finite cases: about 0.5 % at 2 days, 6 to 10 % at 4 days with
   learning rate 1e-6, rising to about 45 % during a 4-day run at 5e-6. Whether a case blows up is set by the
   weights, not by the case (a case dropped before is no more likely to be dropped again). Our working guess,
   not shown, is the loop humidity to cloud to radiation to temperature.
6. **Start of interactive-surface training at 2 days:** about 40 % of cases had a raw norm above 5e6 in the
   first updates, against 4 to 15 % with prescribed surface fluxes.
7. **Not bit-reproducible on GPU.** Two runs of the same code and data differ by 1.7e-3 in the weights after
   two updates.

## C. What the trainer does because of B

All in `train_online_4day.py`.

- Per case: the gradient is clipped to norm 1 before the batch mean (`--episode-clip`), a case is dropped when
  its loss or gradient is non-finite or its raw norm exceeds a limit (`--episode-drop`, 8e14 in the 4-day runs).
  Lines 72 to 73 and 449 to 461.
- `dinosaur.jax_numpy_utils.FLOAT32_DOT_ALGORITHM = jax.lax.Precision.HIGHEST` (lines 34 to 38).
- `--basis-jax`: the spherical-harmonic basis as jax arrays, captured once instead of about 90 numpy copies per
  unrolled step (line 106).
- Radiation every 4 steps (`--radiation-interval 7200`) and `JCM_RRTMGP_COL_CHUNKS` for memory.
- Host terms removed by hydra override (line 146), stop-gradient terms passed as
  `+physics.stop_gradient_terms=[...]` (line 152).
- Loss and network heating only below about 100 hPa (`--tq-top-hpa`, `--wind-top-hpa`, `--heat-top-mask`,
  `--active-top-level 8`).

## D. Forward-only item met on the way

The top sponge level reaches 250 to 420 m/s in multi-year runs on this 38-level grid (mesospheric jets at the
0.01 hPa top). Upstream's `run.health.max_wind_speed` gate stops the run at 250; we raised it to 600 for the
evaluation years. It is not a gradient problem.

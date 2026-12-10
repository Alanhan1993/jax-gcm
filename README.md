# JAX-GCM (JCM)

> **About this branch (`bulk-surface-flux-deposit`).** This is not the JCM release. It is a working branch
> from the online training of the ResCu convection and cloud networks inside JCM, shared to show one finding:
> the multi-day gradient grows by several orders of magnitude through the coupled (implicit) surface heat and
> moisture fluxes of the TTE-TKE vertical diffusion, and is far smaller (4-day window: median 1.6e5 against
> 7e10) when the fluxes come from a bulk formula on the lowest level and are deposited there.
>
> - **Read first:** [`experiments/rescu_online_training/SURFACE_FLUX_NOTES.md`](experiments/rescu_online_training/SURFACE_FLUX_NOTES.md)
>   (what was changed, the gradient tests, the forward runs, what is untested).
> - **Fluxes first, then mixing (added 10 December 2026):** the option `deposit_bulk_diffuse` deposits the bulk
>   fluxes and then mixes heat and humidity in the column, for a user who needs that mixing. It runs forward
>   (a stable one-year run), but the gradient of a 2-day window through it is about 1e5 times that of the
>   deposit without mixing (median 4e7 against 4e2). The likely cause is the steep slopes of the exchange
>   coefficient around its switches; the formulas and the numbers are in the notes.
> - **The change alone:**
>   [compare with `multiday-gradient-fixes`](https://github.com/Alanhan1993/jax-gcm/compare/multiday-gradient-fixes...bulk-surface-flux-deposit).
>   The code is in `jcm/physics/vertical_diffusion/tte_tke/` (`matrix_solver.py`, `vertical_diffusion.py`,
>   tests in `land_coupling_test.py`).
> - **Earlier notes on the gradient:** [`experiments/rescu_online_training/GRADIENT_NOTES.md`](experiments/rescu_online_training/GRADIENT_NOTES.md).
> - **Base:** upstream `dev` at `5138e4c2` (5 November 2026, version 3.1.0), plus the branch
>   `multiday-gradient-fixes` (the ResCu port and the gradient changes). Upstream `dev` has moved on by 266
>   commits since (7 December 2026, still version 3.1.0) and has changed the same two diffusion files, so the
>   branch does not merge into the current `dev` without conflicts.
> - **Not a pull request.** The new modes are options of `TteTkeVerticalDiffusion(prescribed_tphysac_mode=...)`,
>   which belongs to the ResCu port and is not in upstream. They are off by default and change nothing for a
>   run that does not select them.

[![Docs](https://readthedocs.org/projects/jax-gcm/badge/?version=latest)](https://jax-gcm.readthedocs.io/en/latest/)
[![Tests](https://github.com/climate-analytics-lab/jax-gcm/actions/workflows/run_test.yaml/badge.svg?branch=dev)](https://github.com/climate-analytics-lab/jax-gcm/actions/workflows/run_test.yaml)
[![Lint](https://github.com/climate-analytics-lab/jax-gcm/actions/workflows/run_linter.yaml/badge.svg?branch=dev)](https://github.com/climate-analytics-lab/jax-gcm/actions/workflows/run_linter.yaml)
[![PyPI](https://img.shields.io/pypi/v/jcm.svg)](https://pypi.org/project/jcm/)
[![Python](https://img.shields.io/pypi/pyversions/jcm.svg)](https://pypi.org/project/jcm/)
[![License](https://img.shields.io/github/license/climate-analytics-lab/jax-gcm.svg)](LICENSE)

<img src="logo.png" alt="JAX-GCM logo" width="180">

JAX-GCM is a differentiable atmospheric general circulation model written
entirely in JAX. A pluggable dynamical-core interface couples the
[Dinosaur](https://github.com/neuralgcm/dinosaur) spectral backend to modular
SPEEDY, Held-Suarez, and ECHAM-style physics packages.

## Why JCM

- **Flexible.** Switch from lightweight SPEEDY physics to full-fat ECHAM with
  online aerosol by changing one flag — and compose anything in between, term
  by term, through one composable-physics API.
- **Differentiable.** Any output is differentiable with respect to the physics
  parameters, the initial conditions, and the boundary conditions, so gradient
  calibration, data assimilation, and hybrid physics-ML experiments come for
  free from JAX's `jit`, `grad`, and `vmap`.
- **Fast, on whatever you have.** The same configuration runs on CPU, GPU, or
  TPU. ECHAM T63L47 climate with RRTMGP radiation costs roughly 22.7 s per
  simulated day on a single GPU — about 4x faster again with the
  neural-emulated radiation backend — and SPEEDY is cheaper still.

## Installation

```bash
pip install jcm
```

JCM requires Python 3.11 or newer. See
[the getting-started guide](https://jax-gcm.readthedocs.io/en/latest/getting_started.html)
for the development install and the full dependency set.

Upgrading from v2? v3.0 changes unit contracts, public APIs, configuration
group names and checkpoint compatibility — see
[the v2-to-v3 migration guide](https://jax-gcm.readthedocs.io/en/latest/v2_to_v3.html).

## Quick start

Run a short SPEEDY aquaplanet integration from Python:

```python
from jcm.model import Model
from jcm.physics.speedy.speedy_coords import get_speedy_coords

# T31 spectral resolution, 8 vertical levels. Omitting time_step lets the
# Model resolve a numerically stable default from the physics and grid
# (SPEEDY picks 30 min here; the no-limit default for ECHAM/Held-Suarez is
# 12 min).
coords = get_speedy_coords(layers=8, spectral_truncation=31)
model = Model(coords=coords)

predictions = model.run(save_interval=10.0, total_time=120.0)  # days
ds = predictions.to_xarray()
print(ds)
```

## Documentation

- [Getting started](https://jax-gcm.readthedocs.io/en/latest/getting_started.html) — the Python quick start: coords, terrain, physics, running, and analysing output.
- [Running at scale](https://jax-gcm.readthedocs.io/en/latest/running_at_scale.html) — the `python -m jcm.main` Hydra CLI, validated configurations, chunked/resumable runs, Docker, and GPU/batch patterns.
- [ECHAM physics](https://jax-gcm.readthedocs.io/en/latest/echam_physics.html) and [SPEEDY physics](https://jax-gcm.readthedocs.io/en/latest/speedy_physics.html) — scheme notes and references.
- [JAM optics backend seam](https://jax-gcm.readthedocs.io/en/latest/design/jam_optics_mode_seam.html) — how an out-of-tree aerosol-optics pathway (e.g. a neural Mie emulator) plugs into the JAM optics as a `JamOpticsTerm` subclass.
- Example notebooks live in [`notebooks/`](notebooks/).

Full documentation is hosted at
[jax-gcm.readthedocs.io](https://jax-gcm.readthedocs.io/en/latest/).

## Citation

If you use JAX-GCM in your research, please cite:

```bibtex
@article{jcm_gmd_2026,
  title   = {{JCM} v1.1: a differentiable, intermediate-complexity atmospheric model},
  author  = {Davenport, Ellen H. and Madan, J. Varan and Gjini, Rebecca and
             Brzenski, Jared and Ho, Nick and Hsu, Tien-Yiao and Liang, Yueshan and
             Liu, Zhixing and Manivannan, Veeramakali and Pham, Eric and
             Vutukuru, Rohith and Williams, Andrew I. L. and Yang, Zhiqi and
             Yu, Rose and Lutsko, Nicholas J. and Hoyer, Stephan and
             Watson-Parris, Duncan},
  journal = {Geoscientific Model Development},
  volume  = {19},
  pages   = {6451--6466},
  year    = {2026},
  doi     = {10.5194/gmd-19-6451-2026},
  url     = {https://gmd.copernicus.org/articles/19/6451/2026/}
}
```

## License

JAX-GCM is licensed under Apache 2.0. See [`LICENSE`](LICENSE).

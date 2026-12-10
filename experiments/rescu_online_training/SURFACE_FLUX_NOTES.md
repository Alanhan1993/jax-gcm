# Surface fluxes and the multi-day gradient

Notes for the JCM developers. The branch `bulk-surface-flux-deposit` is the branch `multiday-gradient-fixes`
plus two commits in `jcm/` and this file. The notes continue `GRADIENT_NOTES.md` on the growth of the gradient
with the window length: the largest single cause we found for the growth of the reverse-mode gradient
over 2 and 4 days is the way the TTE-TKE vertical diffusion forms the surface heat and moisture fluxes.

## Summary

- With the surface fluxes taken from the coupled implicit solve (ECHAM's Richtmyer-Morton form), the gradient
  of a 4-day window was of order 1e10 to 1e11 per case.
- With the fluxes from a bulk formula on the lowest model level at the start of the step, the same test gave
  1.6e5, all cases finite.
- Removing only the mixing of temperature and humidity, and keeping the coupled fluxes, did not help.
- The forward climate of a one-year run changes little between the forms.
- The bulk form is a term option, off by default. Nothing changes for a run that does not select it.

## How the fluxes are formed

`TteTkeVerticalDiffusion(prescribed_tphysac_mode=...)`, with the interactive surface:

| Mode | Surface heat and moisture flux | Temperature and humidity in the column |
|---|---|---|
| `flux` (the host as it is) | coupled: against the NEW lowest-level value, `X_K = E X_s + F`, with `E`, `F` from the top-down elimination of the column | mixed by the implicit solve |
| `deposit_own` | coupled, as above | not mixed; the flux is added to the lowest layer |
| `deposit_bulk` (new) | bulk formula against the lowest level at the START of the step (`E = 0`, `F = X_K`), as a flux coupler does | not mixed; the flux is added to the lowest layer |
| `deposit_bulk_implicit` (new) | the lowest layer alone takes the flux implicitly (`E = k/(1+k)`) | not mixed; the flux is added to the lowest layer |
| `deposit_bulk_diffuse` (new) | bulk formula, start of the step | the flux is added to the lowest layer, then the column is mixed with a zero-flux bottom |

In every mode the exchange coefficients, the land skin balance, the momentum, the TKE and the cloud condensate
are the host's. The deposit modes follow the SPCAM convention: the host only adds the surface fluxes to the
lowest layer, and the convection scheme (here the ResCu network, an emulator of the embedded cloud-resolving
model) does the vertical mixing of heat and moisture.

In the coupled form the flux depends on `E` and `F`, which hold the diffusivity of every layer through the
tridiagonal elimination, and over land on the skin temperature solved in the same step. In the bulk form it
depends on the lowest level, the surface and the exchange coefficient only (`couple_surface_tiles`,
`surface_bulk`).

Hydra: `+physics.terms.tte_tke_vertical_diffusion.prescribed_tphysac_mode=deposit_bulk`.

## Gradient tests

T63, 38 levels, 30-minute step, float32, full gradient through the window, Hines left out, 12 held-out cases
(one per month), weights from an earlier training with the host form. Length of the gradient of one case with respect to the
network weights; the weights are not updated in these tests.

4-day window (192 steps), median over the cases:

| Surface form | Median case gradient |
|---|---|
| `flux` (coupled flux, mixing) | 7e10 |
| `deposit_own` (coupled flux, no mixing) | 4e11 |
| fluxes prescribed from a stored run, deposited | 9e5 |
| `deposit_bulk` | 1.6e5 (6 cases below 1e4, 2 between 1e4 and 1e6, 4 above 1e6; none non-finite) |

2-day window (96 steps):

| Weights | Surface form | Median | Cases below 1e4 / 1e4 to 1e6 / above 1e6 | Mean cosine between two cases |
|---|---|---|---|---|
| trained | `deposit_own` | 3e4 | 5 / 3 / 3 | |
| trained | prescribed, deposited | 1e3 | | |
| trained | `deposit_bulk` | 4.0e2 | 10 / 1 / 1 | +0.58 |
| trained | `deposit_bulk_implicit` | 3.6e2 | 10 / 0 / 2 | +0.52 |
| untrained ResCu | `deposit_own` | 1.2e6 | 2 / 3 / 7 | -0.14 |
| untrained ResCu | `deposit_bulk` | 2.6e5 | 3 / 5 / 4 | +0.06 |
| untrained ResCu | `deposit_bulk_implicit` | 2.2e5 | 2 / 6 / 4 | +0.15 |

What the tests show and what they do not:

- The coupled flux is the difference between the large and the small rows. `deposit_own` keeps it and drops
  the mixing, and is as large as the host.
- The bulk form does not make the 4-day gradient useful by itself: the directions of the 12 cases were still
  unrelated (mean cosine -0.08). It removes the surge, not the growth with window length.
- Not tested: the gradient of `deposit_bulk_diffuse` (bulk flux with mixing). So the mixing of temperature
  and humidity alone has not been shown to be harmless.
- Why the coupled flux does this has not been measured. A likely reading: the diffusivities depend on
  turbulent energy, shear and stability through steep functions and switches, their derivatives enter the flux
  through the elimination, and the product over 96 or 192 steps compounds a small amplification per step.

## Forward runs

One-year runs from an ERA5 start, untrained ResCu, rain against IMERG over March to December:

| Surface form | Rain mean (mm/day) | RMS | Pattern correlation | Northern ITCZ peak | Net TOA (W/m2) |
|---|---|---|---|---|---|
| `flux` | 2.68 | 1.45 | 0.803 | 6.33 | +8.8 |
| `deposit_own` | 2.73 | 1.52 | 0.782 | 6.40 | +7.1 |
| `deposit_bulk` | 2.65 | 1.43 | 0.806 | 6.77 | +8.3 |
| `deposit_bulk_implicit` | 2.55 | 1.44 | 0.807 | 6.49 | +10.0 |
| IMERG | 2.75 | | | 7.16 | |

`deposit_bulk` is explicit in the flux, so it can overshoot where the exchange is strong and the lowest layer
thin (`k = dt rho C|U| g / dp` above 1). It was stable in all our one-year runs at this resolution and step;
`deposit_bulk_implicit` is the form that cannot overshoot.

## Training with the bulk form

A 1-day stage from the untrained ResCu with `deposit_bulk` (18 cases per update, 5 epochs): the loss fell
from 7.7 at the first update to an epoch mean of 5.3, the global rain of the day-1 forecasts went from 0.6 mm/day below ERA5 to
within 0.1, and the gradients of the cases of one update agreed with a mean cosine of +0.3 to +0.4 in the
first epoch and about +0.05 later. A 2-day stage from those weights is the next step.

The free-running climate did not improve with that training: the one-year tests of the trained weights have
less rain (2.3 to 2.5 against 2.68 mm/day) and a larger net TOA imbalance (+14 to +16 against +5 W/m2) than
the start. That is a result about the 1-day training, not shown to be about the surface form.

## Energy of the deposit

The plain deposit modes leave out the heat of the kinetic energy that the momentum mixing removes (of
order 1 W/m2 in the global mean, an estimate from monthly output and not a model diagnostic) and divide by a layer mass with g = 9.80665 where the model's mass uses
`c.grav` (0.03 % of the fluxes). `deposit_energy_consistent=True` returns that heat at every level and uses
`c.grav`. In a pair of one-year runs the effect was within what two runs differ by anyway (untrained: rain
2.68 and 2.66 mm/day, net TOA +5.3 and +5.5 W/m2; trained: 2.47 and 2.48, +15.9 and +13.5), so it is off by
default and our trainings ran without it.

## What is in the two commits

1. `Bulk surface fluxes deposited in the lowest layer`: `deposit_bulk` and `deposit_bulk_implicit`
   (`matrix_solver.py::couple_surface_tiles(surface_bulk=...)`, the term in `vertical_diffusion.py`), tests in
   `land_coupling_test.py` (`TestBulkSurfaceFluxes`). This is the diffusion code of the 1-day stage and of the
   2-day stage that follows it.
2. `Options of the bulk deposit`: `deposit_bulk_diffuse`, `deposit_energy_consistent`, and
   `skip_unused_heat_moisture_solve` (in the deposit modes the heat and humidity columns are not solved; the
   term output is identical, and the compiled program is 2 to 4 % smaller in this term). Unit-tested. The
   energy-consistent deposit and the skipped solves have been through a gradient of a 2-step window only, the
   energy-consistent deposit also through the one-year runs above; `deposit_bulk_diffuse` through neither.

`pytest jcm/physics/vertical_diffusion/tte_tke/land_coupling_test.py
jcm/physics/vertical_diffusion/tte_tke/vertical_diffusion_test.py`: 105 passed, 1 xfailed.

The trainer in this folder is the one of the 4-day stage; the stages with the bulk form use a later copy with
the same loss and the same gradient path, and add the mode with the Hydra override above.

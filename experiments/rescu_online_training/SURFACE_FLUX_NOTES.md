# Surface fluxes and the multi-day gradient

Notes for the JCM developers. The branch `bulk-surface-flux-deposit` is the branch `multiday-gradient-fixes`
plus two commits in `jcm/` and this file. Updated 10 December 2026 with the tests of the option that deposits
the bulk fluxes and then mixes the column (`deposit_bulk_diffuse`), see the section on it below. The notes continue `GRADIENT_NOTES.md` on the growth of the gradient
with the window length: the largest single cause we found for the growth of the reverse-mode gradient
over 2 and 4 days is the way the TTE-TKE vertical diffusion forms the surface heat and moisture fluxes.

## Summary

- With the surface fluxes taken from the coupled implicit solve (ECHAM's Richtmyer-Morton form), the gradient
  of a 4-day window was of order 1e10 to 1e11 per case.
- With the fluxes from a bulk formula on the lowest model level at the start of the step, the same test gave
  1.6e5, all cases finite.
- Removing only the mixing of temperature and humidity, and keeping the coupled fluxes, did not help.
- Removing only the coupled fluxes, and keeping the mixing, did not help either: with the bulk fluxes deposited
  and the column then mixed (`deposit_bulk_diffuse`), the gradient of a 2-day window was 4e7 against 4e2
  without the mixing. This option runs forward without trouble, so it is there for a user who needs the host
  to mix heat and humidity, but a multi-day gradient through it is not usable as it stands.
- So the gradient was small only when neither the flux nor the column passed temperature and humidity through
  the state-dependent exchange coefficient of the closure. The coupled flux holds that coefficient of every
  layer through the elimination, which is why depositing the coupled flux without mixing did not help. The likely cause is the steep slopes of that
  coefficient around its switches; this is a reading of the formulas and has not been measured.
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
| trained | `deposit_bulk_diffuse` | 4.0e7 | 0 / 4 / 8 | +0.02 |
| untrained ResCu | `deposit_own` | 1.2e6 | 2 / 3 / 7 | -0.14 |
| untrained ResCu | `deposit_bulk` | 2.6e5 | 3 / 5 / 4 | +0.06 |
| untrained ResCu | `deposit_bulk_implicit` | 2.2e5 | 2 / 6 / 4 | +0.15 |
| untrained ResCu | `deposit_bulk_diffuse` | 5.6e8 | 0 / 0 / 12 | +0.07 |

What the tests show and what they do not:

- In the 4-day table the coupled flux is the difference between the large and the small rows. `deposit_own`
  keeps it and drops the mixing, and is as large as the host.
- In the 2-day table the mixing is as harmful as the coupled flux, and more: `deposit_bulk_diffuse` drops the
  coupled flux and keeps the mixing, and is about 1e5 times `deposit_bulk` with the trained weights and about
  2e3 times with the untrained ones. All 12 cases stayed finite, but none was below 1e4, and the directions
  of two cases were unrelated. Only the rows with neither the coupled flux nor the mixing are small.
- The bulk form does not make the 4-day gradient useful by itself: the directions of the 12 cases were still
  unrelated (mean cosine -0.08). It removes the surge, not the growth with window length.
- Not tested: `deposit_bulk_diffuse` over 4 days, and any of the modes with the exchange coefficients kept
  out of the gradient.
- Why the coupled flux and the mixing do this has not been measured. A likely reading: the diffusivities
  depend on turbulent energy, shear and stability through steep functions and switches. Their derivatives
  enter the coupled flux through the elimination and enter the mixed column at every layer, and the product
  over 96 or 192 steps compounds the amplification of one step. The formulas and the steep places are in the
  next section.

## Bulk fluxes, then mixing (`deposit_bulk_diffuse`)

This option is for a user who needs the host to mix heat and humidity in the column, for example with a
convection scheme that does not do the boundary-layer mixing itself. It is the order of CAM5: the surface
fluxes go into the lowest layer first, then the column is mixed with a closed bottom.

Forward, it runs. One-year runs from an ERA5 start with the weights of epoch 4 of the 1-day stage (trained
with `deposit_bulk`), rain against IMERG over March to December:

| Surface form | Rain mean (mm/day) | RMS | Pattern correlation | Northern ITCZ peak | Net TOA (W/m2) |
|---|---|---|---|---|---|
| `deposit_bulk`, `deposit_energy_consistent=True` | 2.48 | 1.64 | 0.736 | 5.66 | +13.5 |
| `deposit_bulk_diffuse` | 2.53 | 1.74 | 0.706 | 6.02 | +12.5 |

The year with the mixing was stable, with the equatorial zonal wind near 100 hPa a little more easterly late
in the year. The rain score is a little lower, as expected for weights trained without the mixing.

Backward, the gradient of a 2-day window is the two `deposit_bulk_diffuse` rows of the table above: 4e7 and
6e8, against 4e2 and 3e5 without the mixing. The loss of the same 2-day forecasts hardly differs (7.83 against
7.92 with the trained weights, 9.73 against 9.81 with the untrained ones), so the forward model is not what
changes; the backward path through the mixing is.

The mixing, for `X` the dry static energy over `c_pd` or the humidity of layer `k`:

    dX_k/dt = (1/dp_k) [ C_(k+1/2) (X_(k+1) - X_k) - C_(k-1/2) (X_k - X_(k-1)) ],    C = g rho K_h / dz

    X_new - X_old = dt L(a X_new + (1 - a) X_old) + r,    a = 1.5

`L` is the operator of the first line, top and bottom closed, and `r = dt g F / dp` in the lowest layer is the
deposited surface flux. This is one tridiagonal solve per variable. With `C` held fixed it is linear and only
smooths the column, and its backward pass is the same smoothing. The coefficient is set anew at every step
from the state (`closure.py`, `moist_buoyancy.py`):

    K_h = S_h(Ri) l sqrt(e)                  Ri = N2 / max(S2, 1e-5 s-2)
    l   = kappa z / (1 + kappa z / lambda)   lambda fixed up to the boundary-layer top, shrinking above it
    stable   (Ri >= 0):  S_h = S_hn / (1 + 2 b Ri sqrt(1 + Ri))
    unstable (Ri <  0):  S_h = S_hn (1 - 3 b Ri u(Ri))
    de/dt = sqrt(e) l (S2 S_m - N2 S_h) - e^(3/2) / (d l),   implicit in sqrt(e),   e >= 1e-10 m2/s2

`N2` is the moist buoyancy from the gradients of temperature, humidity and cloud water, `S2` the squared wind
shear. The turbulent energy `e` is carried from step to step, and `K_h` uses the value of the step before.

Where the slope is steep, by our reading of these formulas (not measured):

- The stable or unstable branch at `Ri = 0`. The value is continuous there, the slope is `-2b` on one side and
  `-3b` on the other, so a small change of `Ri` near neutral changes `K_h` a lot.
- The floor on `e`. Above the floor `K_h` follows `sqrt(e)`, whose slope grows as `e` gets small (5e4 at the
  floor); at the floor the slope is zero. Neighbouring layers can have a very large or no sensitivity.
- `Ri = N2 / S2` where the shear is weak: a small change of temperature or humidity moves `Ri` far.
- The moist buoyancy, which changes abruptly when a layer becomes cloudy, and the boundary-layer top, a level
  index, where the mixing length changes in a jump that the gradient does not see.

The loop is temperature and humidity, then `N2`, `Ri`, `S_h` and `e`, then `K_h`, then the temperature and
humidity of the next step, repeated 96 times in 2 days. Each case has its layers on different sides of each
switch, which fits the unrelated directions of the cases. A switch in the path is not sufficient by itself:
the surface exchange coefficient of the bulk formula has the same kind of stability function, and
`deposit_bulk` stays small. Which of the items above carries the growth has not been measured.

For a user of this option: forward use is fine. For training through several days, the obvious next test is
to keep the exchange coefficients of heat and humidity out of the gradient (the forward model unchanged, no
tuned number). That has not been tried.

## Why the deposit of the coupled flux did not help

`deposit_own` does not mix temperature and humidity in the column, and its gradient is still large. By the
reading above this is expected, because the coupled flux itself contains the exchange coefficient `K_h` of
every layer:

- The implicit solve eliminates the column from the top down and ends with a relation for the lowest level,
  `X_K = E X_s + F`. `E` and `F` are built from `K_h` of every interface of the column.
- The surface flux is taken against that new lowest-level value, so it depends on `E` and `F`, and through
  them on `K_h` of the whole column.
- Only then is the flux added to the lowest layer, and the mixed profile is not used.

The backward path is therefore still temperature and humidity, then `N2`, `Ri` and `e`, then `K_h` of all
layers, then `E` and `F`, then the surface flux, then the lowest layer and the temperature and humidity of the
next step. Leaving out the mixing takes `K_h` out of the direct path of each layer, not out of the flux. The
bulk flux uses the lowest level, the surface and the surface exchange coefficient only, so `K_h` is out of
the path altogether.

The 2-day medians with the trained weights follow that order:

| Surface form | Where `K_h` enters the path of temperature and humidity | Median case gradient |
|---|---|---|
| `deposit_bulk` | nowhere | 4.0e2 |
| `deposit_own` | through the flux, one number per column | 3e4 |
| `deposit_bulk_diffuse` | at every layer | 4.0e7 |

This is a reading of the code path, not a measurement. It does not explain by itself why over 4 days
`deposit_own` (4e11) was larger than the host with the mixing (7e10). A possible reason is that the whole
flux, with its sensitivity to `K_h`, lands in one thin layer and is not spread over the column; that has not
been tested.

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
   energy-consistent deposit also through the one-year runs above; `deposit_bulk_diffuse` through the 2-day
   gradient test and the one-year run of its section (added 10 December 2026 in a commit that changes notes,
   documentation and one comment only).

`pytest jcm/physics/vertical_diffusion/tte_tke/land_coupling_test.py
jcm/physics/vertical_diffusion/tte_tke/vertical_diffusion_test.py`: 105 passed, 1 xfailed.

The trainer in this folder is the one of the 4-day stage; the stages with the bulk form use a later copy with
the same loss and the same gradient path, and add the mode with the Hydra override above.

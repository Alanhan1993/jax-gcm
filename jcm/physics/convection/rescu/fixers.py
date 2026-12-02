"""Procedural rectifiers of the deployed HyCAM ResCu coupling, ported 1:1.

Source of truth: ``ncam_claude/scripts/ncam_mods/coupling_code/
HyCAM-ftorch/ResNet_BN_module_fixer.f90`` (dT_cfl, dq_cfl, deltaq,
correct_RH; md5 dc2c4defb4bc..., the module deployed verbatim in the
production HyCAM cases) and the ``ne_precip`` block of the matching
``physpkg.F90`` (L2359-2392). Every clip range, constant, and quirk is
kept — including the deliberately NON-conserving parts (the disabled
latent-heat compensation in the negative-moisture floor, and
``ne_precip``'s tuned ``/20`` heuristic), because the goal is the
deployed model's behaviour, not an idealized cleanup.

Array convention: profiles are ``(nlev, ...)`` with level index 0 = model
top (the CAM and jcm-physics-internal frame). All Fortran level indices
below are 1-based top-first; the code comments give both.
"""

from __future__ import annotations

import jax.numpy as jnp

from jcm.physics.convection.rescu.cam_saturation import (
    CP, HLATF, HLATV, vqsatd2,
)

# The RH-corrector / ne_precip mixed-phase latent-heat ramp bounds
# (physpkg.F90 / correct_RH). NOTE the ramp is (T-Ti)/(T0-Ti): ~1 just
# below freezing, 0 at Ti, jumping to 1 below Ti — quirky but faithful.
T0_RAMP = 273.0
TI_RAMP = 235.0


def _log_interface_interp(f: jnp.ndarray) -> jnp.ndarray:
    """CAM-style log interpolation between adjacent levels.

    ``f`` is ``(nlev, ...)``; returns ``fhat`` of shape ``(nlev-1, ...)``
    where ``fhat[k]`` interpolates ``f[k]`` (upper) and ``f[k+1]``
    (lower) — the Fortran ``fhat(k+1)`` built from ``f(k), f(k+1)``.
    Falls back to the arithmetic mean where the two values differ by
    less than 1e-6 relative (and guards the log/denominator so the
    unselected branch cannot produce NaN under ``jnp.where``).
    """
    f_up, f_dn = f[:-1], f[1:]
    fmax = jnp.maximum(f_up, f_dn)
    diff = f_up - f_dn
    fdifr = jnp.where(fmax > 0.0, jnp.abs(diff) / jnp.where(fmax > 0, fmax, 1.0), 0.0)
    use_log = fdifr > 1.0e-6
    safe_up = jnp.maximum(f_up, 1.0e-300)
    safe_dn = jnp.maximum(f_dn, 1.0e-300)
    safe_diff = jnp.where(jnp.abs(diff) > 0.0, diff, 1.0)
    log_branch = jnp.log(safe_up / safe_dn) * f_up * f_dn / safe_diff
    return jnp.where(use_log, log_branch, 0.5 * (f_up + f_dn))


def dse_tendency_limit(t, geopotential, dt):
    """``dT_cfl``: per-level dry-static-energy tendency limit [J/kg/s].

    s = cp*T + g*z (with z the full geometric height, i.e. g*z equals
    the geopotential), log-interpolated to interfaces; the limit at
    level k (Fortran 2..pver-1) is -(shat(k+1)-shat(k))/dt. Levels
    outside that range return 0 (no constraint applied there anyway).
    """
    s = CP * t + geopotential
    shat_mid = _log_interface_interp(s)          # (nlev-1, ...)
    lim = jnp.zeros_like(t)
    return lim.at[1:-1].set(-(shat_mid[1:] - shat_mid[:-1]) / dt)


def q_tendency_limit(qv, dt):
    """``dq_cfl``: per-level moisture tendency limit [kg/kg/s].

    Same interface log interpolation on qv. qv is floored at 1e-12
    before interpolation (CAM guarantees qmin=1e-12 via qneg; jcm's
    clip-to-zero would otherwise put an exact 0 into the log branch).
    """
    q = jnp.maximum(qv, 1.0e-12)
    qhat_mid = _log_interface_interp(q)
    lim = jnp.zeros_like(qv)
    return lim.at[1:-1].set(-(qhat_mid[1:] - qhat_mid[:-1]) / dt)


def saturation_deficit_rate(p, t, qv, dt):
    """``deltaq``: (qsat - qv)/dt [kg/kg/s] from CAM ``vqsatd2``."""
    _, qsat, _ = vqsatd2(t, p)
    return (qsat - qv) / dt


def _alpha_ramp(t):
    """The mixed-phase latent-heat weight used by correct_RH/ne_precip."""
    return jnp.where(
        t > T0_RAMP, 0.0,
        jnp.where(t > TI_RAMP, (t - TI_RAMP) / (T0_RAMP - TI_RAMP), 1.0),
    )


def correct_rh(p, t, qv, dt, tau=86400.0):
    """``correct_RH``: relax supersaturation (RH>1) back toward 1.

    Returns the (dT, dqv) INCREMENTS over this step [K], [kg/kg] —
    exactly what the Fortran returns; the caller divides by dt when it
    wants tendencies. Implicit in qsat's T-dependence via dqsatdt, with
    condensational heating (hlatv + alpha*hlatf).
    """
    _, qsat, dqsatdt = vqsatd2(t, p)
    rh0 = qv / qsat
    drh = -(rh0 - 1.0) / tau * dt
    alpha = _alpha_ramp(t)
    fg = (1.0 / jnp.maximum(1.0e-12, qsat)
          + (HLATV + alpha * HLATF) / CP * qv * dqsatdt / (qsat ** 2))
    dqv = jnp.where(rh0 > 1.0, drh / fg, 0.0)
    d_t = -(HLATV + alpha * HLATF) / CP * dqv
    return d_t, dqv


def ne_precip_tendencies(necp, qv, t, pdel, level_mask):
    """``ne_precip``: remove a negative-precip deficit from vapour.

    Args:
        necp: the (non-positive) precip deficit [kg/m²/s] ``(ncols,)``
            (the Fortran works in m/s and multiplies by 1000; starting
            from kg/m²/s absorbs that factor).
        qv: vapour AFTER the RH corrector [kg/kg] ``(nlev, ncols)``.
        t: temperature after the RH corrector [K].
        pdel: layer pressure thickness [Pa].
        level_mask: 1.0 on the NN-active levels (Fortran 7..pver), 0 above.

    Returns (dT/dt [K/s], dq/dt [kg/kg/s]). Faithful to the deployed
    heuristic including the ``/20`` in ``total_q`` — the removal is NOT
    an exact rescale of ``|necp|`` (see the port notes); heating uses
    the same alpha ramp as correct_RH, converted from the Fortran's
    dry-static-energy tendency via cp.
    """
    from jcm.physics.convection.rescu.cam_saturation import GRAVIT

    pdel_active = pdel * level_mask
    necp_scaled = necp * GRAVIT / jnp.sum(pdel_active, axis=0)     # (ncols,)
    total_q = jnp.sum(qv * pdel_active, axis=0) / 20.0
    dq = necp_scaled / total_q * qv * pdel_active                   # (nlev, ncols)
    alpha = _alpha_ramp(t)
    ds = -(HLATV + alpha * HLATF) * dq
    return ds / CP, dq

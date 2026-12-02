"""M2005/SAM gamma-distribution effective radii, port of HyCAM's
``m2005_effradius_han`` (appended to the modified ``radiation.F90`` of
the HyCAM-ftorch coupling; originally adapted from Morrison 2005 by
Minghuai Wang).

This is the routine that turns the NN-cloud outputs (grid-mean #/kg
number concentrations SPNC/SPNI/SPNS plus the super-net condensate)
into the droplet/ice/snow effective sizes CAM's radiation used, so the
jcm port reuses it verbatim for ``CloudData.r_eff_liq`` /
``r_eff_ice`` and the snow blend. All the SAM-vs-CAM constant choices
(rhow=997, dcs=125um, SAM ice lambda bounds, CAM liquid lambda bounds)
match the deployed Fortran; ``effl_fn`` (fixed-number diagnostic) is
not needed and not ported.

Shapes: any; all element-wise. Units: q* in kg/kg (grid mean), n* in
#/kg (grid mean), pres in Pa, tk in K; radii returned in micrometres.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax.scipy.special import gammaln


def _gamma(x):
    return jnp.exp(gammaln(x))


_PI = 3.1415926535897932384626434
_QSMALL = 1.0e-14      # SAM module_mp_graupel value (not CAM's 1e-18)
_RHOW = 997.0          # SAM liquid water density
_RHOI = 500.0
_RHOS = 100.0
_DCS = 125.0e-6        # SAM autoconversion size threshold


def m2005_effradius(ql, nl, qi, ni, qs, ns, cld, pres, tk):
    """Return (effl, effi, res, des) in micrometres.

    effl/effi: liquid/ice effective radii (defaults 10/25 um where the
    in-cloud condensate is below qsmall). res: snow effective radius
    (default 500 um where qs <= 1e-7); des = res*rhos/917*2, the snow
    effective diameter for the Mitchell optics (returned for reference
    and for optical-depth-preserving snow folding).
    """
    ci = _RHOI * _PI / 6.0
    di = 3.0
    cs = _RHOS * _PI / 6.0
    ds = 3.0

    rho = pres / (287.15 * tk)

    cldm = jnp.maximum(cld, 0.0001)
    qlic = jnp.minimum(5.0e-3, jnp.maximum(0.0, ql / cldm))
    qiic = jnp.minimum(5.0e-3, jnp.maximum(0.0, qi / cldm))
    nlic = jnp.maximum(nl, 0.0) / cldm
    niic = jnp.maximum(ni, 0.0) / cldm

    # ---- snow ----
    qs_safe = jnp.maximum(qs, 1.0e-30)
    ns_safe = jnp.maximum(ns, 0.0)
    lams = (_gamma(1.0 + ds) * cs * ns_safe / qs_safe) ** (1.0 / ds)
    lams = jnp.clip(lams, 1.0 / 2000.0e-6, 1.0 / 10.0e-6)
    res = jnp.where(qs > 1.0e-7, 1.5 / lams * 1.0e6, 500.0)
    des = res * _RHOS / 917.0 * 2.0

    # ---- cloud ice ----
    niic = jnp.minimum(niic, qiic * 1.0e20)
    qiic_safe = jnp.maximum(qiic, 1.0e-30)
    lami = (_gamma(1.0 + di) * ci * jnp.maximum(niic, 0.0) / qiic_safe) ** (1.0 / di)
    lami = jnp.clip(lami, 1.0 / (2.0 * _DCS + 100.0e-6), 1.0 / 1.0e-6)
    effi = jnp.where(qiic >= _QSMALL, 1.5 / lami * 1.0e6, 25.0)

    # ---- cloud liquid ----
    nlic = jnp.minimum(nlic, qlic * 1.0e20)
    pgam = 0.0005714 * (nlic * rho / 1.0e6) + 0.2714
    pgam = 1.0 / (pgam ** 2) - 1.0
    pgam = jnp.clip(pgam, 2.0, 10.0)
    qlic_safe = jnp.maximum(qlic, 1.0e-30)
    laml = (_PI / 6.0 * _RHOW * jnp.maximum(nlic, 0.0) * _gamma(pgam + 4.0)
            / (qlic_safe * _gamma(pgam + 1.0))) ** (1.0 / 3.0)
    laml = jnp.clip(laml, (pgam + 1.0) / 50.0e-6, (pgam + 1.0) / 2.0e-6)
    effl = jnp.where(
        qlic >= _QSMALL,
        _gamma(pgam + 4.0) / _gamma(pgam + 3.0) / laml / 2.0 * 1.0e6,
        10.0,
    )
    return effl, effi, res, des

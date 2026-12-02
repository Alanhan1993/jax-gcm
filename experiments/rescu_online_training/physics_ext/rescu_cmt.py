"""rescu_cmt.py (2026-11-15, user: "physics route, my first choice ... do a forward test 1-yr to turn it on"):
convective momentum transport (CMT) for the ResCu host, in ECHAM's cududv form, driven by a convective mass flux DIAGNOSED from
ResCu's own heating. ResCu outputs no wind tendency and SPCAM had no CMT labels, so this is the Tiedtke momentum transport
(mo_cufluxdts cududv: divergence of the half-level deviation momentum flux of a bulk plume) with the plume defined by

    M(p) = -cp * max(Q1, 0) / (g * ds/dp)        [kg m-2 s-1]   (compensating-subsidence balance: cp*Q1 = -g*M*ds/dp)

where Q1 is ResCu's applied temperature tendency (diagnostics["rescu"].dt_applied, K/s), s = cp*T + Phi the dry static energy,
ds/dp clamped to <= -dsdp_floor. The half-level flux is the mean of the two adjacent full-level values, zero at the model top,
tapered linearly in pressure from the lowest heating layer to zero at the surface (ECHAM's sub-cloud zzp taper). Entrainment and
detrainment follow from the vertical change of M; the in-plume wind is the bulk-plume momentum budget d(M*u_u)/dz = E*u - D*u_u
(no pressure-gradient term, as in ECHAM), started at the environment wind at the plume base; the tendency is
du/dt = (F[k+1] - F[k]) / (dp_k/g) with F[k] = M_top[k]*(u_u[k] - u[k-1]) and the top interface copying the one below.
No downdraft. The column integral of the tendency is the flux through the top interface (zero unless the plume reaches it),
so momentum is redistributed, not created. Parameters: scale (default 1), m_max cap on M, dsdp_floor, tend_cap on |du/dt|.

Hydra:  +physics.terms.rescu_cmt._target_=rescu_cmt.ResCuMomentumTransport  (PYTHONPATH includes runs/physics_ext; appended
after the gravity-wave terms it reads the SAME step's ResCu heating). Diagnostics: "rescu_cmt" = dict(mass_flux, dudt, dvdt).
"""
from typing import ClassVar

import jax
import jax.numpy as jnp
from flax import nnx

import jcm.constants as c
from jcm.forcing import ForcingData
from jcm.physics.physics_term import PhysicsTerm
from jcm.physics_interface import PhysicsState, PhysicsTendency
from jcm.terrain import TerrainData


def cmt_tendency(u, v, heating, temperature, geopotential, p_full, p_half, *, scale=1.0, m_max=0.3, dsdp_floor=0.05, tend_cap=2.0e-3):
    """All arrays (nlev, *horiz) top-first except p_half (nlev+1, *horiz). Returns (dudt, dvdt, M_top) with M_top (nlev, *horiz)
    = plume mass flux through the TOP interface of each layer [kg m-2 s-1]."""
    g, cp = c.grav, c.cpd
    nlev = u.shape[0]
    s = cp * temperature + geopotential
    # ds/dp at full levels (central differences, one-sided at the ends), clamped negative with a floor on its magnitude
    dsdp = jnp.concatenate([
        (s[1:2] - s[0:1]) / (p_full[1:2] - p_full[0:1]),
        (s[2:] - s[:-2]) / (p_full[2:] - p_full[:-2]),
        (s[-1:] - s[-2:-1]) / (p_full[-1:] - p_full[-2:-1])], axis=0)
    dsdp = jnp.minimum(dsdp, -dsdp_floor)
    q1 = jnp.maximum(heating, 0.0)
    m_full = jnp.clip(-cp * q1 / (g * dsdp), 0.0, m_max)                     # >= 0, capped
    # half-level flux through the top interface of layer k: mean of layers k-1 and k; zero at the model top
    m_top = jnp.concatenate([jnp.zeros_like(m_full[:1]), 0.5 * (m_full[:-1] + m_full[1:])], axis=0)
    # sub-cloud taper: below the lowest heating layer kb, M_top = M_top[kb] * (ps - p_half[k]) / (ps - p_half[kb])
    active = m_full > 0.0
    idx = jnp.arange(nlev).reshape((nlev,) + (1,) * (u.ndim - 1))
    kb = jnp.max(jnp.where(active, idx, -1), axis=0)                          # lowest (largest index) heating layer, -1 = none
    has = kb >= 0
    kb_c = jnp.maximum(kb, 0)
    ps = p_half[-1]
    p_top = p_half[:-1]                                                        # top-interface pressure of each layer
    m_base = jnp.take_along_axis(m_top, kb_c[None], axis=0)[0]
    pb = jnp.take_along_axis(p_top, kb_c[None], axis=0)[0]
    zzp = (ps - p_top) / jnp.maximum(ps - pb, 1.0)
    below = idx > kb_c[None]
    m_top = jnp.where(below & has[None], m_base[None] * zzp, m_top)
    m_top = jnp.where(has[None], m_top, 0.0)
    # entrainment / detrainment of each layer from the flux change bottom -> top (surface flux = 0)
    m_bot = jnp.concatenate([m_top[1:], jnp.zeros_like(m_top[:1])], axis=0)
    dm = m_top - m_bot
    ent = jnp.maximum(dm, 0.0); det = jnp.maximum(-dm, 0.0)
    # bulk-plume momentum, scanned from the bottom layer upward
    def step(carry, xs):
        mu_b, mv_b, mb = carry
        e, d, mt, ue, ve = xs
        uu_b = jnp.where(mb > 0.0, mu_b / jnp.maximum(mb, 1e-12), ue)
        vu_b = jnp.where(mb > 0.0, mv_b / jnp.maximum(mb, 1e-12), ve)
        mu_t = mu_b + e * ue - d * uu_b
        mv_t = mv_b + e * ve - d * vu_b
        uu_t = jnp.where(mt > 0.0, mu_t / jnp.maximum(mt, 1e-12), ue)
        vu_t = jnp.where(mt > 0.0, mv_t / jnp.maximum(mt, 1e-12), ve)
        mu_t = jnp.where(mt > 0.0, mu_t, 0.0); mv_t = jnp.where(mt > 0.0, mv_t, 0.0)
        return (mu_t, mv_t, mt), (uu_t, vu_t)
    rev = lambda a: a[::-1]
    zero = jnp.zeros_like(u[0])
    _, (uu_r, vu_r) = jax.lax.scan(step, (zero, zero, zero), (rev(ent), rev(det), rev(m_top), rev(u), rev(v)))
    uu = rev(uu_r); vu = rev(vu_r)                                             # plume wind at the top interface of layer k
    # cududv: deviation flux against the environment wind of the level ABOVE the interface; top interface copies the one below
    u_up = jnp.concatenate([u[:1], u[:-1]], axis=0); v_up = jnp.concatenate([v[:1], v[:-1]], axis=0)
    fu = m_top * (uu - u_up); fv = m_top * (vu - v_up)
    fu = fu.at[0].set(fu[1]); fv = fv.at[0].set(fv[1])
    mass = (p_half[1:] - p_half[:-1]) / g
    div = lambda f: jnp.concatenate([f[1:], jnp.zeros_like(f[:1])], axis=0) - f
    dudt = jnp.clip(scale * div(fu) / mass, -tend_cap, tend_cap)
    dvdt = jnp.clip(scale * div(fv) / mass, -tend_cap, tend_cap)
    return dudt, dvdt, m_top


class ResCuMomentumTransport(PhysicsTerm):
    name: ClassVar[str] = "rescu_cmt"
    category: ClassVar[str] = "convective_momentum_transport"
    requires: ClassVar[tuple[str, ...]] = ("rescu", "pressure_full", "pressure_half")
    provides: ClassVar[tuple[str, ...]] = ("rescu_cmt",)

    def __init__(self, scale: float = 1.0, m_max: float = 0.3, dsdp_floor: float = 0.05, tend_cap: float = 2.0e-3, *, rngs=None):
        self.scale = float(scale); self.m_max = float(m_max); self.dsdp_floor = float(dsdp_floor); self.tend_cap = float(tend_cap)

    def initial_carry_state(self, coords):
        return {}

    def __call__(self, state: PhysicsState, diagnostics: dict, forcing: ForcingData, terrain: TerrainData):
        shape = state.temperature.shape
        rc = diagnostics["rescu"]
        heating = jnp.reshape(rc.dt_applied, shape)
        dudt, dvdt, m_top = cmt_tendency(
            state.u_wind, state.v_wind, heating, state.temperature, state.geopotential,
            jnp.reshape(diagnostics["pressure_full"], shape), jnp.reshape(diagnostics["pressure_half"], (shape[0] + 1,) + shape[1:]),
            scale=self.scale, m_max=self.m_max, dsdp_floor=self.dsdp_floor, tend_cap=self.tend_cap)
        zeros = jnp.zeros_like(state.temperature)
        tendency = PhysicsTendency(u_wind=dudt, v_wind=dvdt, temperature=zeros, specific_humidity=zeros,
                                   tracers={k: jnp.zeros_like(t) for k, t in state.tracers.items()})
        return tendency, {**diagnostics, "rescu_cmt": {"mass_flux": m_top, "dudt": dudt, "dvdt": dvdt}}

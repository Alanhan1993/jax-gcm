"""Typed carry structs for the ResCu convection emulator term."""

from __future__ import annotations

import jax.numpy as jnp
import tree_math


@tree_math.struct
class ResCuMemoryBlock:
    """One remembered timestep of ResCu inputs/outputs (a seq2 slot).

    Mirrors the HyCAM pbuf ``*_SEQ`` fields (QV_TEND_SEQ .. PS_SEQ) for
    one time slot. Everything is stored in the NET's units (the
    CAM/SPCAM training units: kg/kg, K, kg/kg/s, K/s, kg/m²/s, Pa), NOT
    jcm physics units, so the assembled input tensor needs no
    re-conversion. Profiles are ``(nlev, ncols)`` top-first; scalars
    ``(ncols,)``. The tendency/condensate entries hold the NN's own
    (post-rectifier) outputs of that step — the deployed ``resflag=2``
    closed-loop convention.
    """

    dq_crm: jnp.ndarray    # NN moisture tendency applied that step [kg/kg/s]
    spdt: jnp.ndarray      # NN temperature tendency [K/s]
    ql: jnp.ndarray        # water vapour input [kg/kg]
    tl: jnp.ndarray        # temperature input [K]
    divq_ls: jnp.ndarray   # large-scale q forcing input [kg/kg/s]
    divt_ls: jnp.ndarray   # large-scale T forcing input [K/s]
    qc: jnp.ndarray        # NN cloud water output [kg/kg]
    qi: jnp.ndarray        # NN cloud ice output [kg/kg]
    fluxq: jnp.ndarray     # surface moisture flux input [kg/m²/s]
    fluxt: jnp.ndarray     # surface heat flux input [K·kg/m²/s]
    spps: jnp.ndarray      # surface pressure input [Pa]

    @classmethod
    def zeros(cls, nodal_shape, nlev):
        prof = lambda: jnp.zeros((nlev,) + tuple(nodal_shape))  # noqa: E731
        surf = lambda: jnp.zeros(tuple(nodal_shape))            # noqa: E731
        return cls(
            dq_crm=prof(), spdt=prof(), ql=prof(), tl=prof(),
            divq_ls=prof(), divt_ls=prof(), qc=prof(), qi=prof(),
            fluxq=surf(), fluxt=surf(), spps=surf(),
        )


@tree_math.struct
class ResCuData:
    """Cross-step carry + diagnostics for the ResCu term.

    ``prev`` is the t-1 memory block and ``prev2`` the t-2 block (the
    seq2 convention). ``q_hist``/``t_hist`` anchor the large-scale
    forcing reconstruction — the state ResCu left behind after all its
    moist tendencies (HyCAM's pbuf Q_HIST/T_HIST, written at the end of
    the moist-physics section), in net units [kg/kg], [K]; next step's
    ``divq_ls = (q_now - q_hist)/dt`` then lumps dynamics + radiation +
    vertical diffusion + GWD exactly as the training data defined it.
    ``steps_done`` counts completed calls so the first ``seed_steps``
    calls can record persistence-seeded memory instead of firing the
    net (the cold-start guard; a checkpoint resume restores this struct
    intact so only a true cold start sees the seeding path).

    ``precip``/``precip_snow`` are the diagnosed surface rates
    [kg/m²/s]; ``dq_applied``/``dt_applied`` the total applied moist
    tendencies (net + rectifiers) in kg/kg/s and K/s, kept visible for
    debugging the port.
    """

    prev: ResCuMemoryBlock
    prev2: ResCuMemoryBlock
    q_hist: jnp.ndarray       # anchor vapour [kg/kg] (nlev, ncols)
    t_hist: jnp.ndarray       # anchor temperature [K] (nlev, ncols)
    steps_done: jnp.ndarray   # int32 scalar
    precip: jnp.ndarray       # total surface precip [kg/m²/s] (ncols,)
    precip_snow: jnp.ndarray  # frozen part [kg/m²/s] (ncols,)
    # Applied-tendency diagnostics live at MODEL levels (zero on any
    # extension levels above the NN window) so they flow to the netCDF
    # output on extended grids like L38; everything else is NN-frame.
    dq_applied: jnp.ndarray   # total applied dq/dt [kg/kg/s] (model nlev, ncols)
    dt_applied: jnp.ndarray   # total applied dT/dt [K/s] (model nlev, ncols)

    @classmethod
    def zeros(cls, nodal_shape, nlev, applied_nlev=None):
        prof = lambda: jnp.zeros((nlev,) + tuple(nodal_shape))  # noqa: E731
        surf = lambda: jnp.zeros(tuple(nodal_shape))            # noqa: E731
        na = nlev if applied_nlev is None else applied_nlev
        return cls(
            prev=ResCuMemoryBlock.zeros(nodal_shape, nlev),
            prev2=ResCuMemoryBlock.zeros(nodal_shape, nlev),
            q_hist=prof(), t_hist=prof(),
            steps_done=jnp.zeros((), dtype=jnp.int32),
            precip=surf(), precip_snow=surf(),
            dq_applied=jnp.zeros((na,) + tuple(nodal_shape)),
            dt_applied=jnp.zeros((na,) + tuple(nodal_shape)),
        )

    def copy(self, **kwargs):
        fields = {
            "prev": self.prev, "prev2": self.prev2,
            "q_hist": self.q_hist, "t_hist": self.t_hist,
            "steps_done": self.steps_done,
            "precip": self.precip, "precip_snow": self.precip_snow,
            "dq_applied": self.dq_applied, "dt_applied": self.dt_applied,
        }
        fields.update(kwargs)
        return ResCuData(**fields)

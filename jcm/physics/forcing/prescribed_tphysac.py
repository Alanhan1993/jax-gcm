"""Prescribed 'tphysac' forcing from the SPCAM training climatology (2026-09-19 experiment).

Loads ``spcam_tphysac_jan_f19.nc`` (jcm_rescu/analysis/make_spcam_tphysac_jan.py: January means of the SPCAM
training fields on the f19 grid) and interpolates it bilinearly to the model's columns:
  stend_ac  [J/kg/s]  dry-static-energy tendency of CAM's after-coupling physics (PBL/vdiff, GWD, ...) -> dT/dt = s/cp
  qtend_ac  [kg/kg/s] its moisture tendency
  FLUXQ     [kg/m2/s] surface moisture flux (positive up)      FLUXT [K kg/m2/s] surface heat flux / cp (positive up)
  SPPS      [Pa]      surface pressure
The 30 CAM5 levels are TOP-FIRST (index 0 = 2.26 hPa lid) and are placed as the BOTTOM 30 model layers (L30/L38
grids only; zero tendency on any extension layers above).
"""
import numpy as np
import jax.numpy as jnp
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from jcm.physics.coords_util import column_lat_lon

CP = 1004.64
HLATV = 2.5008e6
_NN_LEVS = 30


class PrescribedTphysac:
    def __init__(self, path: str):
        ds = xr.open_dataset(path)
        self.lat = np.asarray(ds.lat.values, float)
        self.lon = np.asarray(ds.lon.values, float)
        # sequence file (make_spcam_tphysac_jan_seq.py): per-step bottom-layer
        # stend/qtend + fluxes + ps, (step, lat, lon); climatology file: 30-level
        # stend_ac/qtend_ac + fluxes + ps.
        self.seq = "step" in ds.dims
        # annual file (make_spcam_tphysac_annual.py, 2026-09-20): daily means
        # (day, lat, lon) of FLUXQ/FLUXT/SPPS over the training year; the
        # terms interpolate linearly in time (cyclic) from the step counter.
        self.annual = "day" in ds.dims
        if self.annual:
            keys = ("FLUXQ", "FLUXT", "SPPS")
        else:
            keys = ("stend_bot", "qtend_bot", "FLUXQ", "FLUXT", "SPPS") if self.seq else ("stend_ac", "qtend_ac", "FLUXQ", "FLUXT", "SPPS")
        self.f = {k: np.asarray(ds[k].values, float) for k in keys}
        ds.close()

    def _interp(self, arr, lat_c, lon_c):
        """Bilinear (lat, lon) interpolation with a periodic longitude wrap; arr (..., nlat, nlon)."""
        lon = np.concatenate([self.lon, [self.lon[0] + 360.0]])
        a = np.concatenate([arr, arr[..., :1]], axis=-1)
        lon_c = np.mod(lon_c, 360.0)
        if a.ndim == 2:
            return RegularGridInterpolator((self.lat, lon), a, bounds_error=False, fill_value=None)(np.stack([lat_c, lon_c], -1))
        # (n, nlat, nlon) -> (n, ncols): interpolate all leading slices at once
        pts = np.stack([lat_c, lon_c], -1)
        interp = RegularGridInterpolator((np.arange(a.shape[0]), self.lat, lon), a, bounds_error=False, fill_value=None)
        n = a.shape[0]
        q = np.concatenate([np.repeat(np.arange(n), pts.shape[0])[:, None], np.tile(pts, (n, 1))], axis=1)
        return interp(q).reshape(n, pts.shape[0])

    def columns(self, coords, nlev_model: int) -> dict:
        lat_c, lon_c = column_lat_lon(coords.horizontal)
        lat_c = np.asarray(lat_c) * 180.0 / np.pi; lon_c = np.asarray(lon_c) * 180.0 / np.pi
        f32 = lambda x: jnp.asarray(x, dtype=jnp.float32)  # noqa: E731
        if self.annual:
            g = lambda k: self._interp(self.f[k], lat_c, lon_c)  # noqa: E731  (365, ncols)
            fluxq = g("FLUXQ"); fluxt = g("FLUXT")
            return {"fluxq_daily": f32(fluxq), "fluxt_daily": f32(fluxt), "lhf_daily": f32(fluxq * HLATV),
                    "shf_daily": f32(fluxt * CP), "spps_daily": f32(g("SPPS"))}
        if self.seq:
            # (nstep, ncols) arrays; the terms pick row k = current 1800-s step
            # (run must start at the sequence's first step, Jan 1 00:00).
            g = lambda k: self._interp(self.f[k], lat_c, lon_c)  # noqa: E731  (3-D -> (nstep, ncols))
            fluxq = g("FLUXQ"); fluxt = g("FLUXT")
            return {"dtdt_bot": f32(g("stend_bot") / CP), "dqdt_bot": f32(g("qtend_bot")),
                    "fluxq": f32(fluxq), "fluxt": f32(fluxt), "lhf": f32(fluxq * HLATV), "shf": f32(fluxt * CP), "spps": f32(g("SPPS"))}
        ext = nlev_model - _NN_LEVS
        if ext < 0:
            raise ValueError(f"prescribed tphysac needs the 30 CAM5 levels as the bottom of the column; nlev={nlev_model}")
        def pad(x):
            return np.concatenate([np.zeros((ext, x.shape[1])), x], axis=0) if ext else x
        dtdt = pad(self._interp(self.f["stend_ac"], lat_c, lon_c) / CP)
        dqdt = pad(self._interp(self.f["qtend_ac"], lat_c, lon_c))
        fluxq = self._interp(self.f["FLUXQ"], lat_c, lon_c)
        fluxt = self._interp(self.f["FLUXT"], lat_c, lon_c)
        spps = self._interp(self.f["SPPS"], lat_c, lon_c)
        return {"dtdt": f32(dtdt), "dqdt": f32(dqdt), "fluxq": f32(fluxq), "fluxt": f32(fluxt),
                "lhf": f32(fluxq * HLATV), "shf": f32(fluxt * CP), "spps": f32(spps)}


def pick(pr: dict, k, dt_seconds: float = 1800.0) -> dict:
    """Select the prescribed fields for step ``k`` (traced int scalar).

    Three file kinds: annual daily cycle (``*_daily``, (365, ncols); linear,
    cyclic interpolation in time with the daily means centred at mid-day,
    step 0 = Jan 1 00:00), per-step sequence ((nstep, ncols); row k), and a
    single climatology (constants; also returns the 30-level ``dtdt``/``dqdt``).
    Returns fluxq, fluxt, shf, lhf, spps (+ dtdt_bot/dqdt_bot or dtdt/dqdt
    where the file provides them).
    """
    out = {}
    if "fluxq_daily" in pr:
        nd = pr["fluxq_daily"].shape[0]
        x = k * (dt_seconds / 86400.0) - 0.5
        i0f = jnp.floor(x); w = (x - i0f).astype(pr["fluxq_daily"].dtype)
        i0 = jnp.mod(i0f.astype(jnp.int32), nd); i1 = jnp.mod(i0 + 1, nd)
        for key in ("fluxq", "fluxt", "spps", "shf", "lhf"):
            a = pr[key + "_daily"]
            out[key] = (1.0 - w) * jnp.take(a, i0, axis=0) + w * jnp.take(a, i1, axis=0)
    elif pr["fluxq"].ndim == 2:
        kk = jnp.clip(k, 0, pr["fluxq"].shape[0] - 1)
        for key in ("fluxq", "fluxt", "spps", "shf", "lhf", "dtdt_bot", "dqdt_bot"):
            out[key] = jnp.take(pr[key], kk, axis=0)
    else:
        for key in ("fluxq", "fluxt", "spps", "shf", "lhf", "dtdt", "dqdt"):
            out[key] = pr[key]
    return out

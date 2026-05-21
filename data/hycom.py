"""
HYCOM global ocean model currents via OPeNDAP / ERDDAP.
Used as a fallback when no NOAA OFS covers the requested area.
"""
import numpy as np
from datetime import datetime

# HYCOM GLBv0.08 via ERDDAP — global, ~8km resolution, surface layer
_HYCOM_ERDDAP = "https://tds.hycom.org/thredds/dodsC/GLBy0.08/expt_93.0"


def fetch_hycom_currents(lat_min, lat_max, lon_min, lon_max, dt: datetime, grid_n=40):
    """
    Return (lons_1d, lats_1d, u_2d, v_2d) from HYCOM for the bounding box at dt.
    Resolution is coarser than OFS (~8km vs ~100m).
    """
    try:
        import netCDF4 as nc
        ds = nc.Dataset(_HYCOM_ERDDAP)
        lons, lats, u, v = _extract(ds, lat_min, lat_max, lon_min, lon_max, dt)
        ds.close()
        return lons, lats, u, v
    except Exception:
        return None


def _extract(ds, lat_min, lat_max, lon_min, lon_max, dt: datetime):
    import netCDF4 as nc

    lat_var = ds.variables["lat"][:]
    lon_var = ds.variables["lon"][:]

    # HYCOM stores lon in 0–360; normalise to -180–180 for negative longitudes
    lon_var_360 = lon_var % 360
    lon_target = lon_min % 360, lon_max % 360

    lat_mask = (lat_var >= lat_min) & (lat_var <= lat_max)
    lon_mask = (lon_var_360 >= lon_target[0]) & (lon_var_360 <= lon_target[1])

    lat_idx = np.where(lat_mask)[0]
    lon_idx = np.where(lon_mask)[0]
    if len(lat_idx) == 0 or len(lon_idx) == 0:
        raise ValueError("No HYCOM grid points in bounding box.")

    # Time index
    times = ds.variables["time"]
    t_vals = nc.num2date(times[:], times.units)
    t_diffs = [abs((tv - dt.replace(tzinfo=None)).total_seconds()) for tv in t_vals]
    ti = int(np.argmin(t_diffs))

    lat_sl = slice(lat_idx[0], lat_idx[-1] + 1)
    lon_sl = slice(lon_idx[0], lon_idx[-1] + 1)

    # Surface layer (index 0 in depth)
    u = np.array(ds.variables["water_u"][ti, 0, lat_sl, lon_sl], dtype=float)
    v = np.array(ds.variables["water_v"][ti, 0, lat_sl, lon_sl], dtype=float)

    # Fill masked values
    u = np.where(np.abs(u) > 1e10, np.nan, u)
    v = np.where(np.abs(v) > 1e10, np.nan, v)

    lons_out = (lon_var_360[lon_sl] + 180) % 360 - 180  # back to -180–180
    lats_out = lat_var[lat_sl]

    return np.array(lons_out), np.array(lats_out), u, v

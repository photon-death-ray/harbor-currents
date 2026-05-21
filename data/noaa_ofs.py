"""
NOAA Operational Forecast System (OFS) current data via THREDDS/OPeNDAP.

GOMOFS (Gulf of Maine) covers Boston Harbor on an FVCOM unstructured grid.
We interpolate element-centered velocities to a regular grid using scipy.
"""
import numpy as np
from datetime import datetime
from scipy.interpolate import griddata

# GOMOFS THREDDS base — files are organized by date
_GOMOFS_BASE = (
    "https://opendap.co-ops.nos.noaa.gov/thredds/dodsC/NOAA/GOMOFS/MODELS"
    "/{yyyy}/{mm}/{dd}/nos.gomofs.fields.nowcast.{yyyymmdd}.t{cc}z.nc"
)

# Map of OFS name → THREDDS pattern, covering major US harbors
OFS_CATALOG = {
    "GOMOFS": _GOMOFS_BASE,                                # Gulf of Maine (Boston)
    "CBOFS": (                                              # Chesapeake Bay
        "https://opendap.co-ops.nos.noaa.gov/thredds/dodsC/NOAA/CBOFS/MODELS"
        "/{yyyy}/{mm}/{dd}/nos.cbofs.fields.nowcast.{yyyymmdd}.t{cc}z.nc"
    ),
    "SFBOFS": (                                            # San Francisco Bay
        "https://opendap.co-ops.nos.noaa.gov/thredds/dodsC/NOAA/SFBOFS/MODELS"
        "/{yyyy}/{mm}/{dd}/nos.sfbofs.fields.nowcast.{yyyymmdd}.t{cc}z.nc"
    ),
    "NYOFS": (                                             # New York / New Jersey
        "https://opendap.co-ops.nos.noaa.gov/thredds/dodsC/NOAA/NYOFS/MODELS"
        "/{yyyy}/{mm}/{dd}/nos.nyofs.fields.nowcast.{yyyymmdd}.t{cc}z.nc"
    ),
}

# Bounding boxes [lat_min, lat_max, lon_min, lon_max] for each OFS
OFS_BOUNDS = {
    "GOMOFS": [41.0, 46.0, -71.5, -65.0],
    "CBOFS":  [36.5, 40.0, -77.5, -74.5],
    "SFBOFS": [37.4, 38.3, -122.6, -121.8],
    "NYOFS":  [40.2, 41.1, -74.6, -73.6],
}


def select_ofs(lat_min, lat_max, lon_min, lon_max):
    """Return the OFS name that covers the given bounding box, or None."""
    clat = (lat_min + lat_max) / 2
    clon = (lon_min + lon_max) / 2
    for name, (blt_min, blt_max, bln_min, bln_max) in OFS_BOUNDS.items():
        if blt_min <= clat <= blt_max and bln_min <= clon <= bln_max:
            return name
    return None


def fetch_ofs_currents(lat_min, lat_max, lon_min, lon_max, dt: datetime, grid_n=60):
    """
    Fetch depth-averaged u/v from the appropriate NOAA OFS model and interpolate
    to a regular (grid_n × grid_n) grid covering the bounding box.

    Returns (lons_1d, lats_1d, u_2d, v_2d) or None on failure.
    """
    ofs = select_ofs(lat_min, lat_max, lon_min, lon_max)
    if ofs is None:
        return None

    url = _build_url(OFS_CATALOG[ofs], dt)
    try:
        import netCDF4 as nc
        ds = nc.Dataset(url)
        lons, lats, u_el, v_el = _extract_fvcom(ds, dt)
        ds.close()
    except Exception:
        return None

    # Clip to bounding box
    mask = (
        (lons >= lon_min) & (lons <= lon_max) &
        (lats >= lat_min) & (lats <= lat_max)
    )
    if mask.sum() < 4:
        return None

    # Interpolate unstructured → regular grid
    grid_lons = np.linspace(lon_min, lon_max, grid_n)
    grid_lats = np.linspace(lat_min, lat_max, grid_n)
    GLO, GLA = np.meshgrid(grid_lons, grid_lats)
    pts = np.column_stack([lons[mask], lats[mask]])

    u_grid = griddata(pts, u_el[mask], (GLO, GLA), method="linear")
    v_grid = griddata(pts, v_el[mask], (GLO, GLA), method="linear")
    # Nearest-neighbour fill for edge NaNs
    u_near = griddata(pts, u_el[mask], (GLO, GLA), method="nearest")
    v_near = griddata(pts, v_el[mask], (GLO, GLA), method="nearest")
    u_grid = np.where(np.isnan(u_grid), u_near, u_grid)
    v_grid = np.where(np.isnan(v_grid), v_near, v_grid)

    return grid_lons, grid_lats, u_grid, v_grid


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _build_url(template, dt: datetime):
    # Try the cycle closest to the requested time (00, 06, 12, 18 UTC)
    cc = f"{(dt.hour // 6) * 6:02d}"
    return template.format(
        yyyy=dt.strftime("%Y"),
        mm=dt.strftime("%m"),
        dd=dt.strftime("%d"),
        yyyymmdd=dt.strftime("%Y%m%d"),
        cc=cc,
    )


def _extract_fvcom(ds, dt: datetime):
    """
    Extract depth-averaged u/v (ua/va or u/v) and element-center coords from
    an FVCOM netCDF4 Dataset. Returns arrays at element centers.
    """
    # Coordinates — FVCOM uses lonc/latc for element centers
    if "lonc" in ds.variables:
        lons = ds.variables["lonc"][:].data.ravel()
        lats = ds.variables["latc"][:].data.ravel()
    else:
        lons = ds.variables["lon"][:].data.ravel()
        lats = ds.variables["lat"][:].data.ravel()

    # Time index closest to requested dt
    times = ds.variables["time"]
    t_units = times.units  # e.g. "days since 1858-11-17 00:00:00"
    import netCDF4 as nc
    t_vals = nc.num2date(times[:], t_units)
    t_diffs = [abs((tv - dt.replace(tzinfo=None)).total_seconds()) for tv in t_vals]
    ti = int(np.argmin(t_diffs))

    # Velocity — prefer depth-averaged (ua/va), fall back to surface layer of u/v
    if "ua" in ds.variables:
        u = ds.variables["ua"][ti, :].data.ravel()
        v = ds.variables["va"][ti, :].data.ravel()
    else:
        # Take sigma layer 0 (surface) or average if needed
        u = ds.variables["u"][ti, 0, :].data.ravel()
        v = ds.variables["v"][ti, 0, :].data.ravel()

    return lons, lats, u.astype(float), v.astype(float)

"""
Fetch bathymetric depth grids from NOAA Coastal Relief Model or GEBCO via ERDDAP.
Depth is returned as a positive value (meters below surface); land is 0.
"""
import numpy as np
import requests

_ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"

# Datasets in order of preference (highest resolution first)
# srtm15plus : 15 arc-sec (~450 m) — SRTM15+ global topo/bathy, var = z
# etopo180   : 1 arc-min  (~1.8 km) — ETOPO1 global relief,      var = altitude
_SOURCES = [
    ("srtm15plus", "z"),
    ("etopo180",   "altitude"),
]


def fetch_bathymetry(lat_min: float, lat_max: float, lon_min: float, lon_max: float):
    """
    Return (lons_1d, lats_1d, depth_2d) for the given bounding box.
    depth_2d shape is (len(lats), len(lons)); positive values = water depth in metres.
    """
    for dataset, var in _SOURCES:
        try:
            lons, lats, depth = _fetch_erddap(dataset, var, lat_min, lat_max, lon_min, lon_max)
            return lons, lats, depth
        except Exception:
            continue
    raise RuntimeError("Could not fetch bathymetry from any ERDDAP source.")


def _fetch_erddap(dataset: str, var: str, lat_min, lat_max, lon_min, lon_max):
    url = (
        f"{_ERDDAP}/{dataset}.json?{var}"
        f"[({lat_min:.5f}):({lat_max:.5f})]"
        f"[({lon_min:.5f}):({lon_max:.5f})]"
    )
    r = requests.get(url, timeout=45)
    r.raise_for_status()
    data = r.json()

    rows = data["table"]["rows"]
    lats_set = sorted(set(row[0] for row in rows))
    lons_set = sorted(set(row[1] for row in rows))

    lat_idx = {v: i for i, v in enumerate(lats_set)}
    lon_idx = {v: i for i, v in enumerate(lons_set)}

    # var is elevation (up-positive), convert to depth (down-positive)
    grid = np.full((len(lats_set), len(lons_set)), np.nan)
    for row in rows:
        lat, lon, elev = row[0], row[1], row[2]
        if elev is not None:
            grid[lat_idx[lat], lon_idx[lon]] = elev

    # depth > 0 means water; land/above-water → 0
    depth = np.where(grid < 0, -grid, 0.0)
    return np.array(lons_set), np.array(lats_set), depth

"""
Convert a regular-grid u/v current field to leaflet-velocity JSON format.

leaflet-velocity expects two objects (U then V) each with a GRIB2-style header
describing the grid geometry and a flat data array ordered north-to-south,
west-to-east.
"""
import json
import numpy as np
from datetime import datetime
from typing import Optional


def make_velocity_json(lons: np.ndarray, lats: np.ndarray,
                       u: np.ndarray, v: np.ndarray,
                       ref_time: Optional[datetime] = None) -> str:
    """
    Parameters
    ----------
    lons  : 1D, increasing west→east
    lats  : 1D, increasing south→north
    u, v  : 2D (ny × nx), eastward / northward in m/s
    ref_time : optional timestamp string embedded in JSON header

    Returns
    -------
    JSON string consumable by L.velocityLayer()
    """
    if ref_time is None:
        ref_time = datetime.utcnow()
    ref_str = ref_time.strftime("%Y-%m-%d %H:%M:%S")

    nx, ny   = len(lons), len(lats)
    dx       = float(lons[1] - lons[0])
    dy       = float(lats[1] - lats[0])

    # leaflet-velocity wants data from North→South so flip lat axis
    u_ns = u[::-1, :]
    v_ns = v[::-1, :]

    def _header(param_number):
        return {
            "discipline": 10,             # Oceanographic
            "parameterCategory": 1,       # Currents
            "parameterNumber": param_number,   # 2=U, 3=V
            "parameterUnit": "m.s-1",
            "lo1": float(lons[0]),
            "la1": float(lats[-1]),        # northernmost lat first
            "lo2": float(lons[-1]),
            "la2": float(lats[0]),
            "dx": dx,
            "dy": dy,
            "nx": nx,
            "ny": ny,
            "refTime": ref_str,
        }

    layers = [
        {"header": _header(2), "data": _to_list(u_ns)},
        {"header": _header(3), "data": _to_list(v_ns)},
    ]
    return json.dumps(layers)


def _to_list(arr: np.ndarray) -> list:
    """Flatten to list, replacing NaN with None (JSON null)."""
    flat = arr.ravel().tolist()
    return [None if (x is not None and not isinstance(x, str) and
                     x != x) else x for x in flat]   # x!=x is NaN check

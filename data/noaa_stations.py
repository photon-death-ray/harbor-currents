"""
NOAA CO-OPS current prediction stations + observed data.

Station discovery uses the metadata API (no key required).
Predictions use harmonic constituents; observed fallback uses the data getter API.
"""
import math
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

_META_URL = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi"
_DATA_URL = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
_APP = "harbor_currents_viz"


def fetch_current_stations(lat_min, lat_max, lon_min, lon_max):
    """
    Return a list of NOAA current-prediction stations inside the bounding box.
    Each element is a dict: {id, name, lat, lon}.
    """
    r = requests.get(
        f"{_META_URL}/stations.json",
        params={"type": "currentpredictions", "units": "metric"},
        timeout=30,
    )
    r.raise_for_status()
    seen = set()
    stations = []
    for s in r.json().get("stations", []):
        lat = float(s.get("lat", 0))
        lon = float(s.get("lng", 0))
        sid = s["id"]
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max and sid not in seen:
            seen.add(sid)
            stations.append({"id": sid, "name": s["name"], "lat": lat, "lon": lon})
    return stations


def fetch_current_data(stations, dt: datetime):
    """
    For each station return an observation dict {id, name, lat, lon, u, v, speed, direction}.
    u = eastward (m/s), v = northward (m/s).

    Handles two NOAA response formats:
      • Real-time 'currents'              → data[].{t, s[cm/s], d}
      • Predictions 'currents_predictions' → current_predictions.cp[].{Type, Time,
                                              Velocity_Major[cm/s], meanFloodDir, meanEbbDir}

    For prediction data (max/slack events) the speed at the requested time is
    sinusoidally interpolated between adjacent slack/max events, matching how
    real tidal currents vary through the cycle.
    """
    date_str = dt.strftime("%Y%m%d")
    t_frac   = dt.hour + dt.minute / 60.0   # fractional hour
    results  = []
    for st in stations:
        sid = st["id"]

        # Try real-time first (6-min obs); fall back to tidal predictions
        realtime = _fetch_currents(sid, date_str)
        if realtime:
            closest   = min(realtime, key=lambda r: abs(r["t_hour"] - t_frac))
            speed     = closest["speed"]
            direction = closest["dir"]
        else:
            events = _fetch_predictions_raw(sid, date_str)
            if not events:
                continue
            speed, direction = _interpolate_tidal(events, t_frac)

        u, v = _speed_dir_to_uv(speed, direction)
        results.append({**st, "u": u, "v": v, "speed": speed, "direction": direction})
    return results


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fetch_currents(station_id, date_str):
    """Real-time 6-min current observations (key='data', speed in cm/s)."""
    end_date = (datetime.strptime(date_str, "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")
    params = dict(begin_date=date_str, end_date=end_date, station=station_id,
                  product="currents", interval="h", units="metric",
                  time_zone="gmt", application=_APP, format="json")
    try:
        body = requests.get(_DATA_URL, params=params, timeout=15).json()
        rows = body.get("data") or []
        if not rows:
            return None
        out = []
        for row in rows:
            try:
                out.append({
                    "t_hour": _parse_hour(row.get("t", "")),
                    "speed":  float(row.get("s", 0)) / 100.0,   # cm/s → m/s
                    "dir":    float(row.get("d", 0)),
                })
            except (ValueError, TypeError):
                continue
        return out or None
    except Exception:
        return None


def _fetch_predictions_raw(station_id, date_str):
    """
    Fetch max/slack current prediction events for one station/day.
    Returns list of {t_frac, speed_ms, dir, event_type} or [].
    """
    end_date = (datetime.strptime(date_str, "%Y%m%d") + timedelta(days=1)).strftime("%Y%m%d")
    params = dict(begin_date=date_str, end_date=end_date, station=station_id,
                  product="currents_predictions", interval="MAX_SLACK",
                  units="metric", time_zone="gmt", application=_APP, format="json")
    try:
        body  = requests.get(_DATA_URL, params=params, timeout=15).json()
        items = body.get("current_predictions", {}).get("cp", [])
        out   = []
        for item in items:
            try:
                t_str     = item.get("Time", "")
                t_frac    = _parse_hour_frac(t_str)
                t_type    = item.get("Type", "").lower()
                speed_ms  = abs(float(item.get("Velocity_Major", 0))) / 100.0
                flood_dir = float(item.get("meanFloodDir", 0))
                ebb_dir   = float(item.get("meanEbbDir",   0))
                direction = ebb_dir if t_type == "ebb" else flood_dir
                out.append({"t_frac": t_frac, "speed": speed_ms,
                             "dir": direction, "type": t_type})
            except (ValueError, TypeError):
                continue
        return out
    except Exception:
        return []


def _interpolate_tidal(events, target_frac):
    """
    Sinusoidally interpolate speed between adjacent slack/max events.
    Real tidal currents follow a roughly sinusoidal shape between events.
    """
    if not events:
        return 0.0, 0.0
    events = sorted(events, key=lambda e: e["t_frac"])

    # Find the pair bracketing target_frac
    prev_ev = events[-1]   # wrap-around default
    next_ev = events[0]
    for i, ev in enumerate(events):
        if ev["t_frac"] <= target_frac:
            prev_ev = ev
            next_ev = events[(i + 1) % len(events)]
        else:
            break

    dt = next_ev["t_frac"] - prev_ev["t_frac"]
    if dt <= 0:
        dt += 24.0    # handle midnight wrap-around
    if dt <= 0:
        return prev_ev["speed"], prev_ev["dir"]

    progress = (target_frac - prev_ev["t_frac"]) / dt
    progress = max(0.0, min(1.0, progress))

    # Sinusoidal shape between slack (0) and max current
    if prev_ev["speed"] == 0.0 and next_ev["speed"] > 0.0:
        # slack → max: rising sine
        speed = next_ev["speed"] * math.sin(math.pi / 2 * progress)
        direction = next_ev["dir"]
    elif prev_ev["speed"] > 0.0 and next_ev["speed"] == 0.0:
        # max → slack: falling cosine
        speed = prev_ev["speed"] * math.cos(math.pi / 2 * progress)
        direction = prev_ev["dir"]
    else:
        # linear blend for max→max or slack→slack (rare)
        speed = prev_ev["speed"] * (1 - progress) + next_ev["speed"] * progress
        direction = prev_ev["dir"]

    return speed, direction


def _parse_hour(t_str):
    """Extract integer hour from '2026-05-21 14:25'."""
    try:
        part = t_str.split("T")[1] if "T" in t_str else t_str.split(" ")[1]
        return int(part.split(":")[0])
    except (IndexError, ValueError):
        return 0


def _parse_hour_frac(t_str):
    """Extract fractional hour (e.g. 14.417 for '2026-05-21 14:25')."""
    try:
        part = t_str.split("T")[1] if "T" in t_str else t_str.split(" ")[1]
        h, m = int(part.split(":")[0]), int(part.split(":")[1])
        return h + m / 60.0
    except (IndexError, ValueError):
        return 0.0


def _speed_dir_to_uv(speed, direction_deg):
    """Speed (m/s) + direction (degrees true, flow-toward) → (u_east, v_north)."""
    rad = math.radians(direction_deg)
    return speed * math.sin(rad), speed * math.cos(rad)

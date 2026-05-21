"""
Tidal harmonic current reconstruction from NOAA CO-OPS constituents.

NOAA publishes harmonic constituents (amplitude + phase) for current prediction
stations.  We use these to reconstruct the current vector at any time, then
use bathymetric scaling to extrapolate to the full grid.

Constituent angular frequencies (rad/hour) — fixed by astronomy.
"""
import math
import requests
import numpy as np
from datetime import datetime, timedelta

_META = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi"

# Standard NOAA tidal constituent frequencies in radians/hour
CONSTITUENT_OMEGA = {
    "M2":  0.5058681, "S2":  0.5235988, "N2":  0.4986348, "K2":  0.5267556,
    "K1":  0.2625672, "O1":  0.2434140, "P1":  0.2617994, "Q1":  0.2372440,
    "MF":  0.0030939, "MM":  0.0015212, "SSA": 0.0001928,
    "M4":  1.0117362, "MS4": 1.0294270, "MN4": 1.0045028,
}

T_M2 = 12.4206  # hours per M2 tidal cycle


def fetch_harmonic_constituents(station_id: str):
    """
    Return a list of constituent dicts from NOAA's current predictions API.
    Returns [] if unavailable.
    """
    url = f"{_META}/stations/{station_id}/currentpredictions.json"
    try:
        r = requests.get(url, params={"units": "metric", "application": "harbor_currents"}, timeout=20)
        r.raise_for_status()
        return r.json().get("HarmonicCurrentConstituents", [])
    except Exception:
        return []


def reconstruct_current(constituents, dt: datetime):
    """
    Reconstruct u/v current (m/s) at time dt from harmonic constituents.
    Returns (u_east, v_north) in m/s.
    """
    if not constituents:
        return 0.0, 0.0

    t_hours = (dt - datetime(dt.year, 1, 1)).total_seconds() / 3600.0
    speed_ms = 0.0

    for c in constituents:
        name  = c.get("name", "")
        omega = CONSTITUENT_OMEGA.get(name)
        if omega is None:
            continue
        amp   = float(c.get("amplitude", 0) or 0)
        phase = float(c.get("phase_GMT", 0) or 0)
        speed_ms += amp * math.cos(omega * t_hours - math.radians(phase))

    flood_dir = float(constituents[0].get("flood_direction", 0) or 0)
    ebb_dir   = (flood_dir + 180) % 360
    direction = flood_dir if speed_ms >= 0 else ebb_dir
    spd = abs(speed_ms)
    return spd * math.sin(math.radians(direction)), spd * math.cos(math.radians(direction))


def tidal_phase_label(dt: datetime, constituents):
    """Return 'Flood', 'Ebb', or 'Slack'."""
    u, v = reconstruct_current(constituents, dt)
    speed = math.sqrt(u**2 + v**2)
    if speed < 0.05:
        return "Slack"
    u2, v2 = reconstruct_current(constituents, dt + timedelta(minutes=30))
    return "Flood" if math.sqrt(u2**2 + v2**2) > speed else "Ebb"


# ---------------------------------------------------------------------------
# Tidal cycle field generation
# ---------------------------------------------------------------------------

def compute_tidal_cycle_fields(reference_obs, grid_lons, grid_lats, depth,
                                n_frames=24, ref_harmonics=None, base_dt=None):
    """
    Compute n_frames velocity field snapshots spanning one M2 tidal cycle.

    Physics
    -------
    The spatial pattern (which channel carries flow, how headlands deflect it)
    is computed once from the reference observations using bathymetric
    interpolation.  The temporal scaling at each frame is derived from tidal
    harmonic reconstruction at a reference station (or from a simple cosine
    envelope if harmonics are unavailable).

    Parameters
    ----------
    reference_obs : list of {lon, lat, u, v} at one reference time
    ref_harmonics : NOAA constituent list from fetch_harmonic_constituents()
    base_dt       : reference datetime (used as t=0 of the harmonic series)
    n_frames      : number of frames in the output cycle

    Returns
    -------
    frames      : list of (u_2d, v_2d) arrays, one per frame
    labels      : list of phase label strings (e.g. "Peak Flood", "HW Slack")
    max_speeds  : list of max water speed (m/s) for each frame
    frame_hours : list of hours into the M2 cycle for each frame
    """
    from physics.interpolation import bathymetry_constrained_interpolation

    # ── Spatial pattern at reference time ────────────────────────────────────
    u_ref, v_ref = bathymetry_constrained_interpolation(
        reference_obs, grid_lons, grid_lats, depth
    )
    water = depth > 0.3

    # Characteristic flood direction from mean of reference field
    u_flood_mean = float(np.nanmean(u_ref[water])) if water.any() else 1.0
    v_flood_mean = float(np.nanmean(v_ref[water])) if water.any() else 0.0
    flood_mag    = math.sqrt(u_flood_mean**2 + v_flood_mean**2) or 1.0

    # ── Pre-compute harmonic amplitude at reference time for normalisation ───
    amp_at_t0 = 1.0
    if ref_harmonics and base_dt:
        u_h0, v_h0 = reconstruct_current(ref_harmonics, base_dt)
        amp_at_t0 = math.sqrt(u_h0**2 + v_h0**2) or 1.0

    frames, labels, max_speeds, frame_hours = [], [], [], []

    for i in range(n_frames):
        t_h = i * T_M2 / n_frames

        # ── Scaling factor ────────────────────────────────────────────────
        if ref_harmonics and base_dt:
            dt_i = base_dt + timedelta(hours=t_h)
            u_h, v_h = reconstruct_current(ref_harmonics, dt_i)
            spd_h = math.sqrt(u_h**2 + v_h**2)
            # Sign: project onto flood direction so flood=+, ebb=-
            dot  = u_h * u_flood_mean + v_h * v_flood_mean
            sign = 1.0 if dot >= 0 else -1.0
            f    = sign * spd_h / amp_at_t0
        else:
            # Cosine envelope: peak flood at t=0, HW slack at T/4, max ebb at T/2
            f = math.cos(2 * math.pi * i / n_frames)

        u_frame = u_ref * f
        v_frame = v_ref * f

        # ── Phase label ───────────────────────────────────────────────────
        pct = abs(f)
        if pct < 0.12:
            if f >= 0:
                label = "High Water Slack"
                color = "HW"
            else:
                label = "Low Water Slack"
                color = "LW"
        elif f > 0:
            label = "Peak Flood" if pct > 0.85 else "Flooding"
        else:
            label = "Peak Ebb" if pct > 0.85 else "Ebbing"

        frames.append((u_frame, v_frame))
        labels.append(label)
        max_sp = float(np.nanmax(np.sqrt(u_frame**2 + v_frame**2)[water])) if water.any() else 0.0
        max_speeds.append(round(max_sp, 3))
        frame_hours.append(round(t_h, 2))

    return frames, labels, max_speeds, frame_hours

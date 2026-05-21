"""
Bathymetry-constrained current field interpolation.

Given sparse NOAA station observations, we produce a spatially continuous u/v field
by applying two physical corrections derived from the local depth grid:

1. Continuity scaling — by conservation of volume flux, current speed scales
   inversely with cross-sectional area.  Using depth as a proxy for area:
       u_local ≈ u_ref × (h_ref / h_local)
   This makes currents accelerate in the shallower flats and slow in the deep
   channel, which is the opposite of what naive distance-weighted interpolation
   assumes.

2. Topographic steering — in a narrow channel the bathymetric gradient is
   perpendicular to flow.  We blend the interpolated direction toward the
   along-isobath direction with a strength proportional to the dimensionless
   gradient magnitude |∇h| / h.  Open water (flat bathymetry) is unsteered;
   tight channels are strongly steered.
"""
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter


def bathymetry_constrained_interpolation(observations, grid_lons, grid_lats, depth):
    """
    Parameters
    ----------
    observations : list of dicts with keys {lon, lat, u, v}
    grid_lons    : 1D array, shape (Nx,)
    grid_lats    : 1D array, shape (Ny,)
    depth        : 2D array, shape (Ny, Nx), positive = water depth in metres

    Returns
    -------
    u_grid, v_grid : 2D arrays shape (Ny, Nx) in m/s
    """
    ny, nx = len(grid_lats), len(grid_lons)

    if not observations:
        return np.zeros((ny, nx)), np.zeros((ny, nx))

    obs_lons = np.array([o["lon"] for o in observations])
    obs_lats = np.array([o["lat"] for o in observations])
    obs_u    = np.array([o["u"]   for o in observations])
    obs_v    = np.array([o["v"]   for o in observations])

    LON, LAT = np.meshgrid(grid_lons, grid_lats)
    pts       = np.column_stack([obs_lons, obs_lats])
    gpts      = np.column_stack([LON.ravel(), LAT.ravel()])

    # --- Step 1: baseline interpolation (linear inside hull, nearest outside) ---
    # linear triangulation needs ≥3 non-collinear points; fall back to nearest otherwise
    u_near = griddata(pts, obs_u, gpts, method="nearest")
    v_near = griddata(pts, obs_v, gpts, method="nearest")
    if len(observations) >= 3:
        try:
            u_lin = griddata(pts, obs_u, gpts, method="linear")
            v_lin = griddata(pts, obs_v, gpts, method="linear")
            u_base = np.where(np.isnan(u_lin), u_near, u_lin).reshape(ny, nx)
            v_base = np.where(np.isnan(v_lin), v_near, v_lin).reshape(ny, nx)
        except Exception:
            u_base = u_near.reshape(ny, nx)
            v_base = v_near.reshape(ny, nx)
    else:
        u_base = u_near.reshape(ny, nx)
        v_base = v_near.reshape(ny, nx)

    # --- Step 2: continuity depth-scaling ---
    # Sample depth at each observation station
    obs_depths = _sample_grid(obs_lons, obs_lats, grid_lons, grid_lats, depth)
    valid = obs_depths > 0.5
    ref_depth = float(np.nanmedian(obs_depths[valid])) if valid.any() else 5.0

    safe_depth = np.where(depth > 0.5, depth, np.nan)
    # Clamp ratio to [0.25, 4] so we don't blow up in very shallow patches
    depth_ratio = np.clip(ref_depth / safe_depth, 0.25, 4.0)

    u_scaled = u_base * depth_ratio
    v_scaled = v_base * depth_ratio

    # --- Step 3: topographic steering ---
    # Convert lon/lat spacing to approximate metres
    mean_lat = float(np.mean(grid_lats))
    dy_m = (grid_lats[1] - grid_lats[0]) * 111_320.0
    dx_m = (grid_lons[1] - grid_lons[0]) * 111_320.0 * np.cos(np.radians(mean_lat))

    # Smooth depth before differencing to reduce noise
    depth_sm = gaussian_filter(depth, sigma=2)
    dh_dy, dh_dx = np.gradient(depth_sm, dy_m, dx_m)   # ∂h/∂y, ∂h/∂x in m/m

    grad_mag = np.sqrt(dh_dx**2 + dh_dy**2)

    # Along-isobath unit vector (perpendicular to ∇h, in 2D)
    eps = 1e-12
    t_x = -dh_dy / (grad_mag + eps)   # eastward component of along-channel dir
    t_y =  dh_dx / (grad_mag + eps)   # northward component

    # Channelling strength α ∈ [0, 0.85]: 0 = open water, 1 = fully channelled
    channel_strength = grad_mag / (safe_depth + eps)  # dimensionless
    alpha = np.clip(channel_strength / (channel_strength + 0.3), 0.0, 0.85)
    alpha = np.where(np.isnan(alpha), 0.0, alpha)

    speed = np.sqrt(u_scaled**2 + v_scaled**2)
    # Preserve sign of along-channel projection so we don't reverse the flow
    sign = np.sign(u_scaled * t_x + v_scaled * t_y)
    sign = np.where(sign == 0, 1.0, sign)

    u_steered = (1 - alpha) * u_scaled + alpha * sign * t_x * speed
    v_steered = (1 - alpha) * v_scaled + alpha * sign * t_y * speed

    # --- Step 4: mask land, smooth, re-mask ---
    water = depth > 0.3
    u_out = np.where(water, u_steered, 0.0)
    v_out = np.where(water, v_steered, 0.0)

    u_out = gaussian_filter(u_out, sigma=1.2)
    v_out = gaussian_filter(v_out, sigma=1.2)

    u_out = np.where(water, u_out, 0.0)
    v_out = np.where(water, v_out, 0.0)

    return u_out, v_out


# ---------------------------------------------------------------------------

def _sample_grid(lons, lats, grid_lons, grid_lats, grid_vals):
    """Nearest-neighbour sample of grid_vals at arbitrary (lon, lat) points."""
    out = np.zeros(len(lons))
    for i, (lon, lat) in enumerate(zip(lons, lats)):
        ix = int(np.argmin(np.abs(grid_lons - lon)))
        iy = int(np.argmin(np.abs(grid_lats - lat)))
        out[i] = grid_vals[iy, ix]
    return out

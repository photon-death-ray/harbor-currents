"""
Harbor Current Visualizer — Streamlit app

Data pipeline:
  1. Fetch bathymetry (NOAA CRM or GEBCO)
  2a. NOAA Stations + Bathymetry: sparse observations → physics-constrained grid
  2b. NOAA OFS (GOMOFS etc.): FVCOM model output already on unstructured grid
  2c. HYCOM: global 8 km model via OPeNDAP
  2d. File upload: CSV or NetCDF with u/v columns
  3. Render animated Leaflet map with nautical basemap
"""
import io
import json
from datetime import datetime, date

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go

from data.bathymetry import fetch_bathymetry
from data.noaa_stations import fetch_current_stations, fetch_current_data
from data.noaa_ofs import fetch_ofs_currents, select_ofs
from data.hycom import fetch_hycom_currents
from physics.interpolation import bathymetry_constrained_interpolation
from physics.tidal import fetch_harmonic_constituents, tidal_phase_label, compute_tidal_cycle_fields
from viz.velocity_field import make_velocity_json
from viz.map import build_map_html, build_tidal_map_html

# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
PRESETS = {
    "Dorchester Bay, Boston Harbor": {
        "lat_min": 42.28, "lat_max": 42.345, "lon_min": -71.07, "lon_max": -70.96,
        "center": [42.31, -71.01], "zoom": 13,
    },
    "San Francisco Bay (Central)": {
        "lat_min": 37.70, "lat_max": 37.90, "lon_min": -122.50, "lon_max": -122.20,
        "center": [37.80, -122.38], "zoom": 11,
    },
    "Chesapeake Bay (Upper)": {
        "lat_min": 38.85, "lat_max": 39.30, "lon_min": -76.55, "lon_max": -76.05,
        "center": [39.10, -76.30], "zoom": 11,
    },
    "Puget Sound (Central)": {
        "lat_min": 47.35, "lat_max": 47.70, "lon_min": -122.55, "lon_max": -122.25,
        "center": [47.55, -122.40], "zoom": 11,
    },
    "New York Harbor": {
        "lat_min": 40.55, "lat_max": 40.75, "lon_min": -74.15, "lon_max": -73.90,
        "center": [40.65, -74.02], "zoom": 12,
    },
}

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Harbor Current Visualizer", layout="wide", page_icon="🌊")
st.title("Harbor Current Visualizer")
st.caption(
    "Combines NOAA observations, hydrodynamic model output (OFS/HYCOM), "
    "and local bathymetry to predict surface currents in any US harbor or bay."
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Location")
    preset_name = st.selectbox("Preset harbor / bay", ["Custom"] + list(PRESETS.keys()))

    if preset_name == "Custom":
        col1, col2 = st.columns(2)
        lat_min = col1.number_input("Min lat", value=42.28, format="%.4f")
        lat_max = col2.number_input("Max lat", value=42.345, format="%.4f")
        lon_min = col1.number_input("Min lon", value=-71.07, format="%.4f")
        lon_max = col2.number_input("Max lon", value=-70.96, format="%.4f")
        center = [(lat_min + lat_max) / 2, (lon_min + lon_max) / 2]
        zoom   = 12
    else:
        p = PRESETS[preset_name]
        lat_min, lat_max = p["lat_min"], p["lat_max"]
        lon_min, lon_max = p["lon_min"], p["lon_max"]
        center, zoom     = p["center"], p["zoom"]

    st.header("Time (UTC)")
    sel_date = st.date_input("Date", datetime.utcnow().date())
    sel_hour = st.slider("Hour", 0, 23, datetime.utcnow().hour)
    dt = datetime(sel_date.year, sel_date.month, sel_date.day, sel_hour)

    st.header("Data source")
    ofs_name = select_ofs(lat_min, lat_max, lon_min, lon_max)
    source_options = ["NOAA Stations + Bathymetry", "HYCOM Global Model", "Upload file (CSV / NetCDF)"]
    if ofs_name:
        source_options.insert(1, f"NOAA OFS Model ({ofs_name})")
    source = st.radio("Current data", source_options)

    uploaded = None
    if "Upload" in source:
        uploaded = st.file_uploader("Upload current data", type=["csv", "nc", "nc4"])

    st.header("Visualization")
    tidal_cycle = st.checkbox("Tidal cycle slider (24 frames)", value=True,
                              help="Precomputes the full M2 tidal cycle so you can scrub through time")
    show_bathy = st.checkbox("Show bathymetry overlay", value=True)

    generate = st.button("Generate currents", type="primary", use_container_width=True)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_map, tab_bathy, tab_data, tab_info = st.tabs(
    ["Current Map", "Bathymetry", "Station Data", "How it works"]
)

# ── "How it works" (static) ──────────────────────────────────────────────────
with tab_info:
    st.markdown("""
### Physics pipeline

**NOAA Stations + Bathymetry** (highest spatial fidelity for covered areas)
1. Fetch NOAA CO-OPS current prediction stations inside the bounding box.
2. For each station, retrieve observed currents or harmonic-constituent predictions.
3. Interpolate to a regular grid using linear triangulation (scipy `griddata`).
4. Apply **continuity-based depth scaling**: by conservation of volume flux,
   speed ∝ 1/depth, so currents accelerate in the shallower flats and slow in
   the deep channel compared to what raw station interpolation would give.
5. Apply **topographic steering**: the bathymetric gradient is computed from
   the CRM/GEBCO grid. Where the gradient is steep (channel walls), the current
   direction is blended toward the along-isobath direction. Open water is
   unsteered.

**NOAA OFS Model** (full hydrodynamic physics)
- GOMOFS (Boston/Gulf of Maine), CBOFS (Chesapeake), SFBOFS (SF Bay), NYOFS (New York).
- Finite-volume unstructured grid (FVCOM) already incorporates bathymetry.
- We interpolate from element centres to a regular grid for display.

**HYCOM Global Model**
- 1/12° (~8 km) global model — useful offshore or as a boundary condition.
- Lower resolution than OFS but worldwide coverage.

**Bathymetry**
- NOAA Coastal Relief Model (3 arc-second, ~90 m) via ERDDAP — best for US coasts.
- Falls back to GEBCO 2022 (15 arc-second, ~450 m) globally.
""")

# ── Generate ─────────────────────────────────────────────────────────────────
if not generate:
    with tab_map:
        html = build_map_html(center, zoom)
        components.html(html, height=620)
        st.info("Configure options in the sidebar and click **Generate currents**.")
    st.stop()

# Shared state across tabs
stations = []
obs      = []
u_grid = v_grid = depth_grid = None
grid_lons = grid_lats = None

with st.spinner("Fetching bathymetry…"):
    try:
        grid_lons, grid_lats, depth_grid = fetch_bathymetry(lat_min, lat_max, lon_min, lon_max)
    except Exception as e:
        st.error(f"Bathymetry fetch failed: {e}")
        st.stop()

# ── Source-specific fetch ─────────────────────────────────────────────────────
if "NOAA Stations" in source:
    with st.spinner("Finding NOAA current stations…"):
        stations = fetch_current_stations(lat_min, lat_max, lon_min, lon_max)

    if not stations:
        st.warning(
            "No NOAA current prediction stations found in this bounding box. "
            "Try the OFS or HYCOM source, or widen the area."
        )
        st.stop()

    with st.spinner(f"Fetching data from {len(stations)} station(s)…"):
        obs = fetch_current_data(stations, dt)

    if not obs:
        st.warning("Stations found but no current data returned for this date/hour.")
        st.stop()

    with st.spinner("Applying bathymetric interpolation…"):
        u_grid, v_grid = bathymetry_constrained_interpolation(
            obs, grid_lons, grid_lats, depth_grid
        )

elif "OFS" in source and ofs_name:
    with st.spinner(f"Fetching {ofs_name} model output…"):
        result = fetch_ofs_currents(lat_min, lat_max, lon_min, lon_max, dt)
    if result is None:
        st.error("OFS model data not available for this area or time. Try NOAA Stations.")
        st.stop()
    grid_lons, grid_lats, u_grid, v_grid = result

elif "HYCOM" in source:
    with st.spinner("Fetching HYCOM global model…"):
        result = fetch_hycom_currents(lat_min, lat_max, lon_min, lon_max, dt)
    if result is None:
        st.error("HYCOM data unavailable. Check your internet connection.")
        st.stop()
    grid_lons, grid_lats, u_grid, v_grid = result

elif "Upload" in source:
    if uploaded is None:
        st.warning("Please upload a file in the sidebar.")
        st.stop()
    try:
        if uploaded.name.endswith(".csv"):
            df = pd.read_csv(uploaded)
            # Expect columns: lat, lon, u, v  (or speed, direction)
            if "u" in df.columns and "v" in df.columns:
                obs = df[["lon", "lat", "u", "v"]].rename(
                    columns={"lon": "lon", "lat": "lat"}
                ).to_dict("records")
            elif "speed" in df.columns and "direction" in df.columns:
                import math
                obs = [
                    {
                        "lon": row["lon"], "lat": row["lat"],
                        "u": row["speed"] * math.sin(math.radians(row["direction"])),
                        "v": row["speed"] * math.cos(math.radians(row["direction"])),
                    }
                    for _, row in df.iterrows()
                ]
            else:
                st.error("CSV must have columns: lat, lon, u, v  OR  lat, lon, speed, direction")
                st.stop()
        else:
            import xarray as xr
            ds = xr.open_dataset(io.BytesIO(uploaded.read()))
            u_var = next((v for v in ("u", "water_u", "ua") if v in ds), None)
            v_var = next((v for v in ("v", "water_v", "va") if v in ds), None)
            if not u_var:
                st.error("NetCDF must contain u/v (or water_u/water_v or ua/va) variables.")
                st.stop()
            obs = []
            lv = ds[u_var].values.ravel()
            lv_v = ds[v_var].values.ravel()
            lons_nc = ds["lon"].values.ravel() if "lon" in ds else ds["longitude"].values.ravel()
            lats_nc = ds["lat"].values.ravel() if "lat" in ds else ds["latitude"].values.ravel()
            for lon, lat, u, v in zip(lons_nc, lats_nc, lv, lv_v):
                obs.append({"lon": float(lon), "lat": float(lat), "u": float(u), "v": float(v)})

        u_grid, v_grid = bathymetry_constrained_interpolation(
            obs, grid_lons, grid_lats, depth_grid
        )
    except Exception as e:
        st.error(f"File processing error: {e}")
        st.stop()

# ── Map tab ───────────────────────────────────────────────────────────────────
with tab_map:
    water_mask = depth_grid > 0.3

    # ── Tidal cycle slider path ───────────────────────────────────────────────
    if tidal_cycle and "NOAA Stations" in source and obs:
        # Fetch harmonic constituents for first station with data
        ref_harmonics = []
        for st_candidate in stations[:5]:
            ref_harmonics = fetch_harmonic_constituents(st_candidate["id"])
            if ref_harmonics:
                break

        with st.spinner("Computing 24-frame tidal cycle…"):
            frames, labels, max_speeds, frame_hours = compute_tidal_cycle_fields(
                reference_obs=obs,
                grid_lons=grid_lons,
                grid_lats=grid_lats,
                depth=depth_grid,
                n_frames=24,
                ref_harmonics=ref_harmonics or None,
                base_dt=dt,
            )

        all_vel_json = [
            make_velocity_json(grid_lons, grid_lats, u, v, ref_time=dt)
            for u, v in frames
        ]

        html = build_tidal_map_html(
            center=center, zoom=zoom,
            all_vel_json=all_vel_json,
            labels=labels,
            max_speeds=max_speeds,
            frame_hours=frame_hours,
            depth=depth_grid if show_bathy else None,
            lons=grid_lons,
            lats=grid_lats,
            stations=obs,
        )
        components.html(html, height=700, scrolling=False)

        # Stats row (peak frame)
        peak_idx = int(np.argmax(max_speeds))
        u_peak, v_peak = frames[peak_idx]
        speed_peak = np.sqrt(u_peak**2 + v_peak**2)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Peak flood speed", f"{max_speeds[peak_idx]:.3f} m/s")
        col2.metric("Peak ebb speed",   f"{max_speeds[peak_idx//2 + 12 % 24]:.3f} m/s")
        col3.metric("Stations used", len(obs))
        col4.metric("Tidal frames", len(frames))

    # ── Single time-point path (OFS / HYCOM / Upload / no slider) ────────────
    else:
        vel_json = make_velocity_json(grid_lons, grid_lats, u_grid, v_grid, ref_time=dt)

        if stations and obs:
            harms = fetch_harmonic_constituents(obs[0]["id"])
            phase = tidal_phase_label(dt, harms) if harms else "Unknown"
            emoji = {"Flood": "🔵", "Ebb": "🔴", "Slack": "⚪️"}.get(phase, "⚫")
            st.caption(f"Tidal phase: {emoji} **{phase}**  — enable Tidal cycle slider for full animation")

        html = build_map_html(
            center=center, zoom=zoom,
            velocity_json=vel_json,
            depth=depth_grid, lons=grid_lons, lats=grid_lats,
            stations=obs if obs else None,
            show_bathymetry=show_bathy,
        )
        components.html(html, height=650, scrolling=False)

        speed_grid = np.sqrt(u_grid**2 + v_grid**2)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Max speed",  f"{np.nanmax(speed_grid[water_mask]):.3f} m/s")
        col2.metric("Mean speed", f"{np.nanmean(speed_grid[water_mask]):.3f} m/s")
        col3.metric("Grid points", f"{water_mask.sum():,}")
        col4.metric("Stations used", len(obs))

# ── Bathymetry tab ────────────────────────────────────────────────────────────
with tab_bathy:
    max_d = float(np.nanmax(depth_grid))
    fig = go.Figure(data=go.Heatmap(
        z=depth_grid,
        x=grid_lons,
        y=grid_lats,
        colorscale="Blues",
        reversescale=False,
        zmin=0, zmax=max_d,
        colorbar=dict(title="Depth (m)"),
    ))
    # Add contour lines
    fig.add_trace(go.Contour(
        z=depth_grid, x=grid_lons, y=grid_lats,
        showscale=False, contours_coloring="lines",
        line=dict(color="white", width=0.5),
        contours=dict(start=1, end=max_d, size=max(1, max_d / 8)),
    ))
    # Overlay station locations
    if obs:
        fig.add_trace(go.Scatter(
            x=[o["lon"] for o in obs], y=[o["lat"] for o in obs],
            mode="markers+text",
            marker=dict(size=10, color="orange", symbol="circle"),
            text=[o.get("name", o.get("id", ""))[:12] for o in obs],
            textposition="top center", name="Stations",
        ))
    fig.update_layout(
        title=f"Bathymetry — {preset_name if preset_name != 'Custom' else 'Custom area'}",
        xaxis_title="Longitude", yaxis_title="Latitude",
        height=520, margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Depth source: NOAA Coastal Relief Model (3 arc-sec) or GEBCO 2022. "
        "Contours every ~1/8 of max depth. White = land."
    )

# ── Station data tab ──────────────────────────────────────────────────────────
with tab_data:
    if obs:
        df = pd.DataFrame(obs).rename(columns={
            "id": "Station ID", "name": "Name",
            "lat": "Latitude", "lon": "Longitude",
            "u": "U (m/s)", "v": "V (m/s)",
            "speed": "Speed (m/s)", "direction": "Dir (°T)",
        })
        st.dataframe(df, use_container_width=True)

        # Simple current rose plot
        if "Speed (m/s)" in df.columns:
            fig2 = go.Figure(go.Barpolar(
                r=df["Speed (m/s)"],
                theta=df["Dir (°T)"],
                width=[15] * len(df),
                marker_color=df["Speed (m/s)"],
                marker_colorscale="Viridis",
            ))
            fig2.update_layout(title="Current rose (observed stations)",
                               polar=dict(angularaxis=dict(direction="clockwise")),
                               height=380)
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Station data will appear here after running the analysis.")

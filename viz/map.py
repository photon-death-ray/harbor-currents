"""
Build a self-contained HTML page with:
  • ESRI Ocean basemap + OpenSeaMap nautical overlay
  • leaflet-velocity animated current layer
  • Optional bathymetry heatmap (canvas-rendered contours)
  • Station markers with popup details
"""
import json
import numpy as np

_LEAFLET_CSS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
_LEAFLET_JS  = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
_VEL_CSS     = "https://cdn.jsdelivr.net/npm/leaflet-velocity@2.1.2/dist/leaflet-velocity.min.css"
_VEL_JS      = "https://cdn.jsdelivr.net/npm/leaflet-velocity@2.1.2/dist/leaflet-velocity.min.js"

_ESRI_OCEAN  = "https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}"
_ESRI_OCEAN_REF = "https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Reference/MapServer/tile/{z}/{y}/{x}"
_OPENSEAMAP  = "https://tiles.openseamap.org/seamark/{z}/{x}/{y}.png"


def build_map_html(
    center,
    zoom: int,
    velocity_json=None,
    depth=None,
    lons=None,
    lats=None,
    stations=None,
    show_bathymetry: bool = True,
    viz_type: str = "Animated flow",
) -> str:
    """
    Return a complete HTML document as a string.

    Parameters
    ----------
    center         : [lat, lon]
    zoom           : initial zoom level
    velocity_json  : output of viz.velocity_field.make_velocity_json
    depth          : 2D depth array (Ny × Nx) — used for bathymetry overlay
    lons, lats     : 1D coordinate arrays matching depth
    stations       : list of {name, lat, lon, speed, direction} dicts
    viz_type       : "Animated flow" | "Arrows" | "Both"
    """
    station_js  = _station_markers_js(stations or [])
    bathy_js    = _bathymetry_canvas_js(depth, lons, lats) if (show_bathymetry and depth is not None) else ""
    velocity_js = _velocity_layer_js(velocity_json, viz_type) if velocity_json else ""
    arrow_js    = _arrow_layer_js(velocity_json) if velocity_json and viz_type in ("Arrows", "Both") else ""

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<title>Harbor Current Visualizer</title>
<link rel="stylesheet" href="{_LEAFLET_CSS}"/>
<link rel="stylesheet" href="{_VEL_CSS}"/>
<style>
  html, body, #map {{ margin:0; padding:0; width:100%; height:100%; }}
  .legend {{ background:rgba(255,255,255,0.85); padding:8px 12px; border-radius:6px; font-size:12px; line-height:1.5; }}
  .legend-title {{ font-weight:bold; margin-bottom:4px; }}
  .depth-bar {{ display:inline-block; width:100px; height:10px;
                background: linear-gradient(to right, #eff7fb, #2171b5); vertical-align:middle; }}
</style>
</head>
<body>
<div id="map"></div>
<script src="{_LEAFLET_JS}"></script>
<script src="{_VEL_JS}"></script>
<script>
// ── Base map ──────────────────────────────────────────────────────────────
var map = L.map('map').setView([{center[0]}, {center[1]}], {zoom});

var esriOcean = L.tileLayer('{_ESRI_OCEAN}', {{
  attribution: 'ESRI Ocean Basemap',
  maxZoom: 18
}}).addTo(map);

var esriRef = L.tileLayer('{_ESRI_OCEAN_REF}', {{
  attribution: 'ESRI Ocean Reference', opacity: 0.9
}}).addTo(map);

var seamarks = L.tileLayer('{_OPENSEAMAP}', {{
  attribution: 'OpenSeaMap', opacity: 0.8
}});

// ── Layer control ─────────────────────────────────────────────────────────
var baseMaps = {{ "ESRI Ocean": esriOcean }};
var overlays = {{ "Nautical marks (OpenSeaMap)": seamarks }};

// ── Bathymetry canvas overlay ─────────────────────────────────────────────
{bathy_js}

// ── Velocity / arrow layers ───────────────────────────────────────────────
{velocity_js}
{arrow_js}

// ── Station markers ───────────────────────────────────────────────────────
{station_js}

// ── Layer control ─────────────────────────────────────────────────────────
L.control.layers(baseMaps, overlays, {{collapsed: false}}).addTo(map);

// ── Depth legend ──────────────────────────────────────────────────────────
var legend = L.control({{position: 'bottomright'}});
legend.onAdd = function() {{
  var div = L.DomUtil.create('div', 'legend');
  div.innerHTML = '<div class="legend-title">Water Depth</div>'
    + '<span style="color:#eff7fb">■</span> shallow '
    + '<span class="depth-bar"></span>'
    + ' deep <span style="color:#2171b5">■</span>'
    + '<br><small>Arrows = current direction &amp; speed</small>';
  return div;
}};
legend.addTo(map);
</script>
</body>
</html>"""
    return html


# ---------------------------------------------------------------------------
# private helpers
# ---------------------------------------------------------------------------

def _velocity_layer_js(velocity_json: str, viz_type: str) -> str:
    if viz_type == "Arrows":
        return ""
    return f"""
var velocityData = {velocity_json};
var velLayer = L.velocityLayer({{
    displayValues: true,
    displayOptions: {{
        velocityType: 'Current',
        displayPosition: 'bottomleft',
        displayEmptyString: 'No current data',
        speedUnit: 'm/s'
    }},
    data: velocityData,
    maxVelocity: 1.5,
    velocityScale: 0.03,
    colorScale: ['#1a9850','#66bd63','#d9ef8b','#fee08b','#fdae61','#f46d43','#d73027','#a50026']
}});
velLayer.addTo(map);
overlays['Animated currents'] = velLayer;
"""


def _arrow_layer_js(velocity_json: str) -> str:
    """Render a sparse quiver grid using L.Marker with rotated arrow icons."""
    return f"""
var velData = {velocity_json};
// Parse u/v grids from leaflet-velocity JSON
(function() {{
  var uData = velData[0], vData = velData[1];
  var hdr = uData.header;
  var nx=hdr.nx, ny=hdr.ny, lo1=hdr.lo1, la1=hdr.la1, dx=hdr.dx, dy=hdr.dy;
  var arrows = L.layerGroup();
  var step = Math.max(1, Math.round(nx / 20));   // ~20 arrows across
  for (var iy = 0; iy < ny; iy += step) {{
    for (var ix = 0; ix < nx; ix += step) {{
      var idx = iy * nx + ix;
      var u = uData.data[idx], v = vData.data[idx];
      if (u == null || v == null) continue;
      var speed = Math.sqrt(u*u + v*v);
      if (speed < 0.02) continue;
      var lat = la1 - iy * dy;
      var lon = lo1 + ix * dx;
      var angleDeg = Math.atan2(u, v) * 180 / Math.PI;
      var maxSpd = 1.5;
      var t = Math.min(speed / maxSpd, 1.0);
      // green → yellow → red interpolation
      var r = Math.round(t < 0.5 ? 2*t*253 : 253 + (2*t-1)*(160-253));
      var g = Math.round(t < 0.5 ? 166 + (2*t)*(219-166) : 219 - (2*t-1)*219);
      var b = Math.round(t < 0.5 ? 47  - (2*t)*47        : 0);
      var color = 'rgb('+r+','+g+','+b+')';
      var size = Math.min(36, 14 + speed * 22);
      var icon = L.divIcon({{
        html: '<div style="transform:rotate(' + angleDeg + 'deg);'
              + 'font-size:' + size + 'px;line-height:1;color:' + color + ';'
              + 'text-shadow:0 0 4px rgba(0,0,0,0.8),0 0 2px #000;">➤</div>',
        className: '', iconAnchor: [size/2, size/2]
      }});
      var marker = L.marker([lat, lon], {{icon: icon}})
        .bindPopup('Speed: ' + speed.toFixed(3) + ' m/s');
      arrows.addLayer(marker);
    }}
  }}
  arrows.addTo(map);
  overlays['Current arrows'] = arrows;
}})();
"""


def _bathymetry_canvas_js(depth: np.ndarray, lons: np.ndarray, lats: np.ndarray) -> str:
    """Render depth as a semi-transparent canvas image overlay."""
    if depth is None or lons is None or lats is None:
        return ""

    ny, nx = depth.shape
    max_d = float(np.nanmax(depth)) or 1.0

    # Downsample for performance if grid is very large
    step = max(1, max(ny, nx) // 120)
    d_ds = depth[::step, ::step]
    l_ds = lons[::step]
    t_ds = lats[::step]

    rows_js = json.dumps(d_ds.tolist())
    lons_js = json.dumps(l_ds.tolist())
    lats_js = json.dumps(t_ds.tolist())

    return f"""
(function() {{
  var depth = {rows_js};
  var lons  = {lons_js};
  var lats  = {lats_js};
  var maxD  = {max_d:.2f};
  var ny = depth.length, nx = depth[0].length;

  var canvas = document.createElement('canvas');
  canvas.width = nx; canvas.height = ny;
  var ctx = canvas.getContext('2d');
  var img = ctx.createImageData(nx, ny);

  for (var iy = 0; iy < ny; iy++) {{
    for (var ix = 0; ix < nx; ix++) {{
      var d = depth[iy][ix];
      var idx = ((ny - 1 - iy) * nx + ix) * 4;  // flip y for canvas
      if (d <= 0) {{
        img.data[idx+3] = 0;  // land — transparent
      }} else {{
        var t = Math.pow(d / maxD, 0.6);
        img.data[idx]   = Math.round(239 - t * 207);  // R
        img.data[idx+1] = Math.round(247 - t * 114);  // G
        img.data[idx+2] = Math.round(251 - t * 88);   // B
        img.data[idx+3] = 140;                          // alpha
      }}
    }}
  }}
  ctx.putImageData(img, 0, 0);
  var url = canvas.toDataURL();
  var bounds = [[{float(lats[0]):.5f}, {float(lons[0]):.5f}],
                [{float(lats[-1]):.5f}, {float(lons[-1]):.5f}]];
  var bathyLayer = L.imageOverlay(url, bounds, {{opacity: 0.55}});
  bathyLayer.addTo(map);
  overlays['Bathymetry depth'] = bathyLayer;
}})();
"""


def build_tidal_map_html(
    center,
    zoom: int,
    all_vel_json: list,        # list of velocity JSON strings, one per frame
    labels: list,              # phase label per frame, e.g. "Peak Flood"
    max_speeds: list,          # max water speed (m/s) per frame
    frame_hours: list,         # hours into M2 cycle per frame
    depth=None,
    lons=None,
    lats=None,
    stations=None,
) -> str:
    """
    Build a self-contained HTML page with a tidal cycle slider.

    All 24 (or n) velocity frames are embedded as JS arrays so that scrubbing
    the slider requires zero server round-trips. leaflet-velocity's setData()
    is used to hot-swap the current field as the slider moves.
    """
    n_frames  = len(all_vel_json)
    bathy_js  = _bathymetry_canvas_js(depth, lons, lats) if depth is not None else ""
    station_js = _station_markers_js(stations or [])

    # Embed all velocity JSON objects as a JS array literal
    frames_js = ",\n".join(all_vel_json)

    # Build parallel label / speed JS arrays
    labels_js     = json.dumps(labels)
    speeds_js     = json.dumps(max_speeds)
    hours_js      = json.dumps(frame_hours)

    # Tidal phase colour per frame: flood=blue, slack=grey, ebb=red
    def _phase_color(label):
        if "Flood" in label:   return "#2166ac"
        if "Ebb"   in label:   return "#d6604d"
        return "#888888"
    colors_js = json.dumps([_phase_color(l) for l in labels])

    T_M2 = 12.4206

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<title>Harbor Current Visualizer — Tidal Cycle</title>
<link rel="stylesheet" href="{_LEAFLET_CSS}"/>
<link rel="stylesheet" href="{_VEL_CSS}"/>
<style>
  html, body {{ margin:0; padding:0; width:100%; height:100%; font-family:sans-serif; }}
  #map {{ position:absolute; top:0; left:0; right:0; bottom:140px; }}

  /* ── Tidal control panel ── */
  #tide-panel {{
    position:absolute; bottom:0; left:0; right:0; height:140px;
    background:rgba(15,20,35,0.96);
    color:#e8eaf0; display:flex; flex-direction:column;
    justify-content:center; padding:8px 18px; box-sizing:border-box;
    border-top:2px solid #2d3a5a; z-index:1000;
  }}
  #tide-panel .row1 {{ display:flex; align-items:center; gap:12px; margin-bottom:6px; }}
  #phase-dot  {{ width:14px; height:14px; border-radius:50%; flex-shrink:0; background:#888; }}
  #phase-text {{ font-size:15px; font-weight:700; flex:1; }}
  #speed-text {{ font-size:13px; color:#a0b0c8; }}
  #time-text  {{ font-size:12px; color:#7090b0; }}

  /* slider track */
  #tide-panel .slider-wrap {{ position:relative; margin:4px 0 2px; }}
  #tide-slider {{
    width:100%; height:6px; appearance:none; outline:none; border-radius:3px;
    background: linear-gradient(to right,
      #2166ac 0%, #2166ac 25%,   /* flood */
      #888 25%, #888 26%,         /* HW slack */
      #d6604d 26%, #d6604d 75%,  /* ebb */
      #888 75%, #888 76%,         /* LW slack */
      #2166ac 76%, #2166ac 100%  /* flood again */
    );
    cursor:pointer;
  }}
  #tide-slider::-webkit-slider-thumb {{
    appearance:none; width:18px; height:18px; border-radius:50%;
    background:#fff; border:2px solid #ccc; box-shadow:0 1px 4px rgba(0,0,0,0.5);
    cursor:grab;
  }}
  #tide-slider::-moz-range-thumb {{
    width:18px; height:18px; border-radius:50%;
    background:#fff; border:2px solid #ccc;
  }}

  /* phase markers under slider */
  .phase-markers {{
    display:flex; justify-content:space-between;
    font-size:10px; color:#708090; margin-top:2px; padding:0 2px;
  }}

  /* buttons */
  #tide-panel .row3 {{ display:flex; align-items:center; gap:8px; margin-top:4px; }}
  .tide-btn {{
    background:#1e2d4a; color:#c0d0e8; border:1px solid #3a4f6a;
    border-radius:4px; padding:4px 12px; cursor:pointer; font-size:13px;
  }}
  .tide-btn:hover {{ background:#2a3f60; }}
  #btn-play {{ background:#1a4080; min-width:90px; }}
  #btn-play:hover {{ background:#1e55aa; }}
  #speed-mult {{ font-size:12px; color:#7090b0; margin-left:auto; }}

  /* map legend */
  .legend {{ background:rgba(255,255,255,0.88); padding:7px 10px;
             border-radius:5px; font-size:11px; line-height:1.5; }}
</style>
</head>
<body>
<div id="map"></div>

<!-- ── Tidal control panel ─────────────────────────────────────────────── -->
<div id="tide-panel">
  <div class="row1">
    <div id="phase-dot"></div>
    <span id="phase-text">—</span>
    <span id="speed-text"></span>
    <span id="time-text"></span>
  </div>
  <div class="slider-wrap">
    <input type="range" id="tide-slider" min="0" max="{n_frames-1}" value="0" step="1"/>
  </div>
  <div class="phase-markers">
    <span>Max Flood</span><span>HW Slack</span>
    <span>Max Ebb</span><span>LW Slack</span><span>Max Flood</span>
  </div>
  <div class="row3">
    <button class="tide-btn" id="btn-prev">&#9664;</button>
    <button class="tide-btn" id="btn-play">&#9654; Play</button>
    <button class="tide-btn" id="btn-next">&#9654;</button>
    <span id="speed-mult">1× speed</span>
  </div>
</div>

<script src="{_LEAFLET_JS}"></script>
<script src="{_VEL_JS}"></script>
<script>
// ── Embedded tidal cycle data ──────────────────────────────────────────────
var ALL_FRAMES  = [{frames_js}];
var ALL_LABELS  = {labels_js};
var ALL_SPEEDS  = {speeds_js};
var ALL_HOURS   = {hours_js};
var ALL_COLORS  = {colors_js};
var N_FRAMES    = {n_frames};
var T_M2        = {T_M2};

// ── Base map ──────────────────────────────────────────────────────────────
var map = L.map('map', {{zoomControl:true}}).setView([{center[0]}, {center[1]}], {zoom});

L.tileLayer('{_ESRI_OCEAN}',     {{attribution:'ESRI Ocean', maxZoom:18}}).addTo(map);
L.tileLayer('{_ESRI_OCEAN_REF}', {{opacity:0.85}}).addTo(map);

var seamarksLayer = L.tileLayer('{_OPENSEAMAP}', {{opacity:0.75}});
var overlays = {{ 'Nautical marks': seamarksLayer }};

// ── Bathymetry ────────────────────────────────────────────────────────────
{bathy_js}

// ── Station markers ───────────────────────────────────────────────────────
{station_js}

// ── Velocity layer (starts at frame 0) ───────────────────────────────────
var velLayer = L.velocityLayer({{
  displayValues: true,
  displayOptions: {{
    velocityType: 'Current', displayPosition: 'bottomleft',
    displayEmptyString: 'No data', speedUnit: 'm/s'
  }},
  data: ALL_FRAMES[0],
  maxVelocity: 1.5,
  velocityScale: 0.03,
  colorScale: ['#1a9850','#66bd63','#d9ef8b','#fee08b','#fdae61','#f46d43','#d73027','#a50026']
}});
velLayer.addTo(map);
overlays['Animated currents'] = velLayer;

L.control.layers({{'ESRI Ocean': L.tileLayer('{_ESRI_OCEAN}',{{maxZoom:18}})}},
                  overlays, {{collapsed:false}}).addTo(map);

// ── Legend ────────────────────────────────────────────────────────────────
var legend = L.control({{position:'topright'}});
legend.onAdd = function() {{
  var d = L.DomUtil.create('div','legend');
  d.innerHTML = '<b>Current speed</b><br>'
    + '<span style="color:#1a9850">&#9632;</span> slow &nbsp;'
    + '<span style="color:#fdae61">&#9632;</span> moderate &nbsp;'
    + '<span style="color:#a50026">&#9632;</span> fast<br>'
    + '<small style="color:#555">&#9679; = NOAA station</small>';
  return d;
}};
legend.addTo(map);

// ── Slider logic ──────────────────────────────────────────────────────────
var currentFrame = 0;
var playInterval = null;
var playSpeed    = 500;  // ms per frame

var slider   = document.getElementById('tide-slider');
var phaseDot = document.getElementById('phase-dot');
var phaseText= document.getElementById('phase-text');
var speedText= document.getElementById('speed-text');
var timeText = document.getElementById('time-text');
var btnPlay  = document.getElementById('btn-play');
var speedMult= document.getElementById('speed-mult');

function goToFrame(n) {{
  n = ((n % N_FRAMES) + N_FRAMES) % N_FRAMES;
  currentFrame = n;
  slider.value = n;

  velLayer.setData(ALL_FRAMES[n]);

  var label = ALL_LABELS[n];
  var spd   = ALL_SPEEDS[n];
  var hrs   = ALL_HOURS[n];
  var col   = ALL_COLORS[n];

  phaseDot.style.background = col;
  phaseText.textContent      = label;
  phaseText.style.color      = col === '#888888' ? '#b0b8c8' : col;
  speedText.textContent      = 'Max ' + spd.toFixed(2) + ' m/s';
  timeText.textContent       = 't = ' + hrs.toFixed(1) + ' h  ('
    + Math.round(hrs / T_M2 * 100) + '% of cycle)';
}}

slider.addEventListener('input', function() {{
  goToFrame(parseInt(this.value));
}});

document.getElementById('btn-prev').addEventListener('click', function() {{
  stopPlay(); goToFrame(currentFrame - 1);
}});
document.getElementById('btn-next').addEventListener('click', function() {{
  stopPlay(); goToFrame(currentFrame + 1);
}});

btnPlay.addEventListener('click', function() {{
  if (playInterval) {{ stopPlay(); }}
  else {{ startPlay(); }}
}});

function startPlay() {{
  btnPlay.textContent = '⏸ Pause';
  playInterval = setInterval(function() {{
    goToFrame((currentFrame + 1) % N_FRAMES);
  }}, playSpeed);
}}
function stopPlay() {{
  if (playInterval) {{ clearInterval(playInterval); playInterval = null; }}
  btnPlay.textContent = '▶ Play';
}}

// Cycle through playback speeds on double-click
var SPEEDS = [500, 250, 100];
var speedIdx = 0;
btnPlay.addEventListener('dblclick', function(e) {{
  e.preventDefault();
  speedIdx = (speedIdx + 1) % SPEEDS.length;
  playSpeed = SPEEDS[speedIdx];
  speedMult.textContent = [1,2,5][speedIdx] + '× speed';
  if (playInterval) {{ stopPlay(); startPlay(); }}
}});

// ── Initialise at frame 0 ─────────────────────────────────────────────────
goToFrame(0);
</script>
</body>
</html>"""


def _station_markers_js(stations: list) -> str:
    if not stations:
        return ""
    lines = []
    for st in stations:
        popup = (
            f"<b>{st['name']}</b><br>"
            f"ID: {st['id']}<br>"
            f"Speed: {st.get('speed', 0):.3f} m/s<br>"
            f"Dir: {st.get('direction', 0):.0f}°"
        )
        lines.append(
            f"L.circleMarker([{st['lat']}, {st['lon']}], "
            f"{{radius:7, color:'#ff6600', fillColor:'#ff9933', fillOpacity:0.9}})"
            f".bindPopup({json.dumps(popup)}).addTo(map);"
        )
    return "\n".join(lines)

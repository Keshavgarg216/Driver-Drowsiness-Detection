# dashboard.py — Premium Upgraded Dashboard
from flask import Flask, render_template_string, jsonify, Response
from flask_socketio import SocketIO
import sqlite3, threading, time, cv2, base64
import numpy as np
from config import DB_PATH

app    = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ── Live data store ───────────────────────────────────────
_live_data = {
    "ear": 0.0, "mar": 0.0, "fps": 0.0,
    "alert": "", "pitch": 0.0,
    "stats": {}, "events": [],
    "ear_history":  [],
    "mar_history":  [],
    "time_history": [],
    "frame": ""
}
_lock = threading.Lock()

def update_live(ear, mar, fps, alert, pitch=0.0, frame=None):
    with _lock:
        _live_data["ear"]   = round(ear, 3)
        _live_data["mar"]   = round(mar, 3)
        _live_data["fps"]   = round(fps, 1)
        _live_data["alert"] = alert
        _live_data["pitch"] = round(pitch, 1)

        # Rolling history (last 60 points)
        ts = time.strftime("%H:%M:%S")
        _live_data["ear_history"].append(ear)
        _live_data["mar_history"].append(mar)
        _live_data["time_history"].append(ts)
        if len(_live_data["ear_history"]) > 60:
            _live_data["ear_history"].pop(0)
            _live_data["mar_history"].pop(0)
            _live_data["time_history"].pop(0)

        # Encode frame for live stream
        if frame is not None:
            _, buf = cv2.imencode('.jpg', frame, 
                                  [cv2.IMWRITE_JPEG_QUALITY, 70])
            _live_data["frame"] = base64.b64encode(
                buf.tobytes()).decode('utf-8')

def _fetch_db():
    try:
        conn = sqlite3.connect(DB_PATH)
        cur  = conn.cursor()
        cur.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT 20")
        rows = cur.fetchall()
        cur.execute("SELECT COUNT(*) FROM events")
        total = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM events WHERE alert='WARNING'")
        warn = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM events WHERE alert='DANGER'")
        danger = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM events WHERE alert='CRITICAL'")
        critical = cur.fetchone()[0]
        conn.close()
        return rows, {"total": total, "warning": warn,
                      "danger": danger, "critical": critical}
    except:
        return [], {"total":0,"warning":0,"danger":0,"critical":0}

def _broadcast_loop():
    while True:
        events, stats = _fetch_db()
        with _lock:
            _live_data["stats"]  = stats
            _live_data["events"] = [list(e) for e in events]
        socketio.emit("update", _live_data)
        time.sleep(0.3)

# ── HTML Dashboard ────────────────────────────────────────
DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Drowsiness Detection — Dashboard</title>
<script src="https://cdn.socket.io/4.0.0/socket.io.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  :root {
    --bg:      #0d1117;
    --card:    #161b22;
    --border:  #30363d;
    --text:    #e6edf3;
    --muted:   #8b949e;
    --blue:    #58a6ff;
    --green:   #3fb950;
    --yellow:  #d29922;
    --orange:  #f0883e;
    --red:     #f85149;
    --purple:  #bc8cff;
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Segoe UI', system-ui, sans-serif;
    min-height: 100vh;
  }

  /* ── Header ── */
  .header {
    background: linear-gradient(135deg, #161b22 0%, #1c2128 100%);
    border-bottom: 1px solid var(--border);
    padding: 16px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 100;
    backdrop-filter: blur(10px);
  }
  .header-left { display:flex; align-items:center; gap:12px; }
  .logo { font-size:28px; }
  .header h1 {
    font-size: 20px;
    font-weight: 700;
    background: linear-gradient(90deg, var(--blue), var(--purple));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .header-right { display:flex; align-items:center; gap:16px; }
  .live-badge {
    display: flex;
    align-items: center;
    gap: 6px;
    background: rgba(63,185,80,0.15);
    border: 1px solid rgba(63,185,80,0.3);
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 600;
    color: var(--green);
  }
  .pulse {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--green);
    animation: pulse 1.5s infinite;
  }
  @keyframes pulse {
    0%,100% { opacity:1; transform:scale(1); }
    50%      { opacity:0.4; transform:scale(0.8); }
  }
  .clock {
    font-size: 13px;
    color: var(--muted);
    font-family: monospace;
  }

  /* ── Layout ── */
  .container { padding: 20px 24px; }

  /* Alert Banner */
  .alert-banner {
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 16px;
    font-weight: 700;
    transition: all 0.3s ease;
    border: 1px solid transparent;
  }
  .banner-ok       { background:rgba(63,185,80,0.1);  border-color:rgba(63,185,80,0.3);  color:var(--green);  }
  .banner-warning  { background:rgba(210,153,34,0.1); border-color:rgba(210,153,34,0.3); color:var(--yellow); }
  .banner-danger   { background:rgba(240,136,62,0.1); border-color:rgba(240,136,62,0.3); color:var(--orange); }
  .banner-critical {
    background: rgba(248,81,73,0.15);
    border-color: rgba(248,81,73,0.5);
    color: var(--red);
    animation: flash 0.5s infinite alternate;
  }
  @keyframes flash { from { opacity:1; } to { opacity:0.6; } }

  /* Main grid */
  .main-grid {
    display: grid;
    grid-template-columns: 340px 1fr;
    gap: 20px;
    margin-bottom: 20px;
  }

  /* Camera card */
  .camera-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }
  .camera-card .card-header {
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.8px;
  }
  #live-feed {
    width: 100%;
    aspect-ratio: 4/3;
    object-fit: cover;
    display: block;
    background: #000;
  }
  .camera-stats {
    padding: 12px 16px;
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 8px;
  }
  .cam-stat {
    text-align: center;
    padding: 8px;
    background: rgba(255,255,255,0.03);
    border-radius: 8px;
  }
  .cam-stat .val {
    font-size: 18px;
    font-weight: 700;
    color: var(--blue);
  }
  .cam-stat .lbl {
    font-size: 10px;
    color: var(--muted);
    text-transform: uppercase;
    margin-top: 2px;
  }

  /* Metrics grid */
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 16px;
    align-content: start;
  }
  .metric-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
    position: relative;
    overflow: hidden;
  }
  .metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 12px 12px 0 0;
  }
  .metric-card.blue::before  { background: var(--blue); }
  .metric-card.green::before { background: var(--green); }
  .metric-card.yellow::before{ background: var(--yellow); }
  .metric-card.purple::before{ background: var(--purple); }
  .metric-label {
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 8px;
  }
  .metric-value {
    font-size: 38px;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 6px;
  }
  .metric-sub {
    font-size: 11px;
    color: var(--muted);
  }
  .metric-bar {
    height: 4px;
    background: rgba(255,255,255,0.08);
    border-radius: 4px;
    margin-top: 10px;
    overflow: hidden;
  }
  .metric-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.3s ease;
  }

  /* Charts */
  .charts-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-bottom: 20px;
  }
  .chart-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
  }
  .card-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 16px;
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.8px;
  }

  /* Stats row */
  .stats-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-bottom: 20px;
  }
  .stat-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
  }
  .stat-num {
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 4px;
  }
  .stat-label {
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.8px;
  }

  /* Events table */
  .table-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    margin-bottom: 20px;
  }
  .table-header {
    padding: 16px 20px;
    border-bottom: 1px solid var(--border);
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.8px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  table { width:100%; border-collapse:collapse; }
  th {
    padding: 10px 16px;
    text-align: left;
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.6px;
    border-bottom: 1px solid var(--border);
    background: rgba(255,255,255,0.02);
  }
  td {
    padding: 12px 16px;
    font-size: 13px;
    border-bottom: 1px solid rgba(48,54,61,0.5);
  }
  tr:last-child td { border-bottom: none; }
  tr:hover td { background: rgba(255,255,255,0.02); }
  .badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
  }
  .badge-warning  { background:rgba(210,153,34,0.2); color:var(--yellow); border:1px solid rgba(210,153,34,0.3); }
  .badge-danger   { background:rgba(240,136,62,0.2); color:var(--orange); border:1px solid rgba(240,136,62,0.3); }
  .badge-critical { background:rgba(248,81,73,0.2);  color:var(--red);    border:1px solid rgba(248,81,73,0.3); }

  /* Scrollbar */
  ::-webkit-scrollbar { width:6px; }
  ::-webkit-scrollbar-track { background: var(--bg); }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius:3px; }
</style>
</head>
<body>

<!-- Header -->
<div class="header">
  <div class="header-left">
    <span class="logo">🚗</span>
    <h1>Driver Drowsiness Detection System</h1>
  </div>
  <div class="header-right">
    <div class="live-badge">
      <div class="pulse"></div>
      LIVE
    </div>
    <div class="clock" id="clock">--:--:--</div>
  </div>
</div>

<div class="container">

  <!-- Alert Banner -->
  <div class="alert-banner banner-ok" id="alert-banner">
    <span id="alert-icon">✅</span>
    <span id="alert-text">System Active — Driver Alert</span>
  </div>

  <!-- Main Grid: Camera + Metrics -->
  <div class="main-grid">

    <!-- Camera Feed -->
    <div class="camera-card">
      <div class="card-header">
        <span>📷</span> Live Camera Feed
      </div>
      <img id="live-feed" src="" alt="Camera Feed">
      <div class="camera-stats">
        <div class="cam-stat">
          <div class="val" id="fps-val">--</div>
          <div class="lbl">FPS</div>
        </div>
        <div class="cam-stat">
          <div class="val" id="pitch-val">--</div>
          <div class="lbl">Head Pitch</div>
        </div>
        <div class="cam-stat">
          <div class="val" id="session-time">00:00</div>
          <div class="lbl">Session</div>
        </div>
      </div>
    </div>

    <!-- Metrics -->
    <div class="metrics-grid">

      <!-- EAR -->
      <div class="metric-card blue">
        <div class="metric-label">Eye Aspect Ratio (EAR)</div>
        <div class="metric-value" id="ear-val"
             style="color:var(--blue)">0.000</div>
        <div class="metric-sub">Threshold: 0.200</div>
        <div class="metric-bar">
          <div class="metric-bar-fill" id="ear-bar"
               style="width:0%;background:var(--blue)"></div>
        </div>
      </div>

      <!-- MAR -->
      <div class="metric-card yellow">
        <div class="metric-label">Mouth Aspect Ratio (MAR)</div>
        <div class="metric-value" id="mar-val"
             style="color:var(--yellow)">0.000</div>
        <div class="metric-sub">Threshold: 0.600 (yawn)</div>
        <div class="metric-bar">
          <div class="metric-bar-fill" id="mar-bar"
               style="width:0%;background:var(--yellow)"></div>
        </div>
      </div>

      <!-- Total Alerts -->
      <div class="metric-card red" style="--red:#f85149">
        <div class="metric-label">Total Alerts Today</div>
        <div class="metric-value" id="total-val"
             style="color:var(--red)">0</div>
        <div class="metric-sub">All severity levels</div>
      </div>

      <!-- Model Accuracy -->
      <div class="metric-card green">
        <div class="metric-label">Model Accuracy</div>
        <div class="metric-value"
             style="color:var(--green)">99.14%</div>
        <div class="metric-sub">ResNet18 — GTX 1650</div>
        <div class="metric-bar">
          <div class="metric-bar-fill"
               style="width:99.14%;background:var(--green)"></div>
        </div>
      </div>

    </div>
  </div>

  <!-- Stats Row -->
  <div class="stats-row">
    <div class="stat-card">
      <div class="stat-num" style="color:var(--green)" id="s-ok">0</div>
      <div class="stat-label">✅ Alert Frames</div>
    </div>
    <div class="stat-card">
      <div class="stat-num" style="color:var(--yellow)"
           id="s-warn">0</div>
      <div class="stat-label">⚠ Warning Events</div>
    </div>
    <div class="stat-card">
      <div class="stat-num" style="color:var(--orange)"
           id="s-danger">0</div>
      <div class="stat-label">🔶 Danger Events</div>
    </div>
    <div class="stat-card">
      <div class="stat-num" style="color:var(--red)"
           id="s-critical">0</div>
      <div class="stat-label">🚨 Critical Events</div>
    </div>
  </div>

  <!-- Charts -->
  <div class="charts-grid">
    <div class="chart-card">
      <div class="card-header"><span>📈</span> EAR Over Time</div>
      <canvas id="earChart" height="120"></canvas>
    </div>
    <div class="chart-card">
      <div class="card-header"><span>👄</span> MAR Over Time</div>
      <canvas id="marChart" height="120"></canvas>
    </div>
  </div>

  <!-- Events Table -->
  <div class="table-card">
    <div class="table-header">
      <span>📋</span> Recent Drowsiness Events
    </div>
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Timestamp</th>
          <th>Alert Level</th>
          <th>EAR</th>
          <th>MAR</th>
          <th>Head Pitch</th>
          <th>Session ID</th>
        </tr>
      </thead>
      <tbody id="events-body"></tbody>
    </table>
  </div>

</div><!-- /container -->

<script>
const socket = io();
let sessionStart = Date.now();
let frameCount   = 0;

// Clock
setInterval(() => {
  document.getElementById('clock').textContent =
    new Date().toLocaleTimeString();
  const elapsed = Math.floor((Date.now() - sessionStart) / 1000);
  const m = String(Math.floor(elapsed/60)).padStart(2,'0');
  const s = String(elapsed % 60).padStart(2,'0');
  document.getElementById('session-time').textContent = m+':'+s;
}, 1000);

// Charts
function makeChart(id, label, color, threshold) {
  const ctx = document.getElementById(id).getContext('2d');
  return new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        {
          label: label,
          data: [],
          borderColor: color,
          backgroundColor: color + '20',
          fill: true,
          tension: 0.4,
          pointRadius: 0,
          borderWidth: 2
        },
        {
          label: 'Threshold',
          data: [],
          borderColor: '#f85149',
          borderDash: [6,3],
          pointRadius: 0,
          fill: false,
          borderWidth: 1.5
        }
      ]
    },
    options: {
      animation: false,
      responsive: true,
      scales: {
        x: {
          ticks: { color:'#8b949e', maxTicksLimit:8, font:{size:10} },
          grid:  { color:'rgba(48,54,61,0.5)' }
        },
        y: {
          ticks: { color:'#8b949e', font:{size:10} },
          grid:  { color:'rgba(48,54,61,0.5)' },
          min: 0, max: threshold * 2.5
        }
      },
      plugins: {
        legend: { labels:{ color:'#e6edf3', font:{size:11} } }
      }
    }
  });
}

const earChart = makeChart('earChart', 'EAR', '#58a6ff', 0.20);
const marChart = makeChart('marChart', 'MAR', '#d29922', 0.60);

function updateChart(chart, labels, data, threshold) {
  chart.data.labels = labels;
  chart.data.datasets[0].data = data;
  chart.data.datasets[1].data = new Array(labels.length).fill(threshold);
  chart.update('none');
}

// Main update handler
socket.on('update', function(d) {

  // EAR
  const ear = d.ear || 0;
  document.getElementById('ear-val').textContent = ear.toFixed(3);
  document.getElementById('ear-val').style.color =
    ear < 0.20 ? '#f85149' : '#58a6ff';
  document.getElementById('ear-bar').style.width =
    Math.min(ear / 0.4 * 100, 100) + '%';
  document.getElementById('ear-bar').style.background =
    ear < 0.20 ? '#f85149' : '#58a6ff';

  // MAR
  const mar = d.mar || 0;
  document.getElementById('mar-val').textContent = mar.toFixed(3);
  document.getElementById('mar-val').style.color =
    mar > 0.60 ? '#f85149' : '#d29922';
  document.getElementById('mar-bar').style.width =
    Math.min(mar / 1.0 * 100, 100) + '%';

  // FPS + Pitch
  document.getElementById('fps-val').textContent =
    (d.fps || 0).toFixed(1);
  document.getElementById('pitch-val').textContent =
    (d.pitch || 0).toFixed(1) + '°';

  // Alert Banner
  const banner = document.getElementById('alert-banner');
  const icon   = document.getElementById('alert-icon');
  const text   = document.getElementById('alert-text');
  const alerts = {
    'WARNING':  ['banner-warning',  '⚠️',  'WARNING — Early Drowsiness Detected'],
    'DANGER':   ['banner-danger',   '🔶', 'DANGER — Sustained Drowsiness!'],
    'CRITICAL': ['banner-critical', '🚨', 'CRITICAL — Immediate Action Required!'],
  };
  banner.className = 'alert-banner';
  if (d.alert && alerts[d.alert]) {
    banner.classList.add(alerts[d.alert][0]);
    icon.textContent = alerts[d.alert][1];
    text.textContent = alerts[d.alert][2];
  } else {
    banner.classList.add('banner-ok');
    icon.textContent = '✅';
    text.textContent = 'System Active — Driver Alert';
  }

  // Stats
  const st = d.stats || {};
  document.getElementById('total-val').textContent    = st.total    || 0;
  document.getElementById('s-warn').textContent      = st.warning  || 0;
  document.getElementById('s-danger').textContent    = st.danger   || 0;
  document.getElementById('s-critical').textContent  = st.critical || 0;
  document.getElementById('s-ok').textContent        =
    Math.max(0, frameCount - (st.total || 0));
  frameCount++;

  // Charts
  if (d.time_history) {
    updateChart(earChart, d.time_history, d.ear_history, 0.20);
    updateChart(marChart, d.time_history, d.mar_history, 0.60);
  }

  // Camera feed
  if (d.frame) {
    document.getElementById('live-feed').src =
      'data:image/jpeg;base64,' + d.frame;
  }

  // Events table
  const tbody = document.getElementById('events-body');
  tbody.innerHTML = '';
  (d.events || []).forEach((ev, i) => {
    const bc = {
      'WARNING':  'badge-warning',
      'DANGER':   'badge-danger',
      'CRITICAL': 'badge-critical'
    }[ev[4]] || '';
    tbody.innerHTML += `
      <tr>
        <td style="color:var(--muted)">${i+1}</td>
        <td style="font-family:monospace;font-size:12px">${ev[1]}</td>
        <td><span class="badge ${bc}">${ev[4]}</span></td>
        <td>${parseFloat(ev[2]).toFixed(3)}</td>
        <td>${parseFloat(ev[3]).toFixed(3)}</td>
        <td>${parseFloat(ev[5] || 0).toFixed(1)}°</td>
        <td style="color:var(--muted);font-family:monospace;
                   font-size:11px">${ev[6]}</td>
      </tr>`;
  });
});
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)

@app.route("/api/stats")
def api_stats():
    return jsonify(_live_data)

def start_dashboard():
    t1 = threading.Thread(target=_broadcast_loop, daemon=True)
    t1.start()
    t2 = threading.Thread(
        target=lambda: socketio.run(
            app, host="0.0.0.0", port=5000,
            debug=False, use_reloader=False,
            allow_unsafe_werkzeug=True
        ), daemon=True
    )
    t2.start()
    print("[DASHBOARD] ✅ Running at http://localhost:5000")

if __name__ == "__main__":
    print("[DASHBOARD] Starting at http://localhost:5000")
    t = threading.Thread(target=_broadcast_loop, daemon=True)
    t.start()
    socketio.run(app, host="0.0.0.0", port=5000,
                 debug=False, use_reloader=False,
                 allow_unsafe_werkzeug=True)
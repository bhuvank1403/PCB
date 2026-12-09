"""Localhost web dashboard and HTTP API for PCB inspection (stdlib ThreadingHTTPServer)."""

from __future__ import annotations

import argparse
import cgi
import io
import json
import os
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from pcb_batch_replay import DEFAULT_VAL_DIR, build_deterministic_manifest
from pcb_inspection import DEFAULT_MODEL_PATH, PCBInspectionService
from pcb_quality import QualityGateConfig
from pcb_roi import ROISpec
from pcb_storage import InspectionStore


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "runtime_data" / "pcb_inspections.sqlite3"
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PCB Micro-Defect Inspection Dashboard</title>
<style>
  :root {
    --bg: #f6f7f8;
    --card: #ffffff;
    --ink: #111418;
    --muted: #5a636e;
    --border: #d8dde3;
    --accent: #1f2937;
    --ok: #15803d;
    --warn: #b45309;
    --bad: #b91c1c;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    line-height: 1.45;
  }
  header {
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 14px 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  header h1 { font-size: 18px; margin: 0; font-weight: 600; }
  .meta-bar { font-size: 12px; color: var(--muted); }
  main { max-width: 1260px; margin: 20px auto; padding: 0 20px; display: grid; gap: 18px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 16px;
  }
  .card h2 { font-size: 15px; margin: 0 0 12px 0; font-weight: 600; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  button {
    background: var(--accent);
    color: #fff;
    border: 1px solid var(--accent);
    border-radius: 4px;
    padding: 7px 14px;
    font-size: 13px;
    cursor: pointer;
  }
  button.secondary {
    background: #fff;
    color: var(--ink);
    border: 1px solid var(--border);
  }
  button:disabled { opacity: 0.55; cursor: not-allowed; }
  input[type="number"], input[type="file"] {
    font-size: 13px;
    padding: 5px 8px;
    border: 1px solid var(--border);
    border-radius: 4px;
    background: #fff;
  }
  .badge {
    display: inline-block;
    padding: 3px 8px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: #f1f3f5;
  }
  .state-DEFECT_FLAGGED, .state-ERROR { color: var(--bad); border-color: #fecaca; background: #fef2f2; }
  .state-REVIEW_REQUIRED, .state-REACQUIRE_REQUIRED { color: var(--warn); border-color: #fde68a; background: #fffbeb; }
  .state-NO_DEFECT_DETECTED { color: var(--ok); border-color: #bbf7d0; background: #f0fdf4; }
  .img-box {
    border: 1px solid var(--border);
    background: #fafafa;
    min-height: 220px;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: auto;
  }
  .img-box img { max-width: 100%; height: auto; display: block; cursor: zoom-in; }
  .img-box img.zoomed { max-width: none; cursor: zoom-out; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); }
  th { font-weight: 600; color: var(--muted); background: #fafafa; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }
  .muted { color: var(--muted); font-size: 12px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>PCB Micro-Defect Inspection</h1>
    <div class="meta-bar" id="sysMeta">Loading system metadata...</div>
  </div>
  <div class="row">
    <a href="/api/export"><button class="secondary" type="button">Export CSV</button></a>
  </div>
</header>
<main>
  <div class="grid-2">
    <section class="card">
      <h2>Inspect Image Upload</h2>
      <form id="uploadForm" class="row">
        <input type="file" id="fileInput" name="image" accept=".png,.jpg,.jpeg,.bmp" required />
        <button type="submit" id="inspectBtn">Run Inspection</button>
      </form>
      <p class="muted" style="margin-top:8px;">
        Single-image inspection (max 16 MB). High confidence &gt; 0.55; Review 0.25&ndash;0.55.
        Confidence scores are not calibrated probabilities.
      </p>
    </section>
    <section class="card">
      <h2>Dataset Replay Simulation (Validation Set)</h2>
      <div class="row">
        <label class="muted">Frames: <input type="number" id="replayCount" value="1" min="1" max="20" style="width:70px;" /></label>
        <button type="button" id="replayStepBtn">Run Replay Step</button>
        <button type="button" class="secondary" id="replayResetBtn">Reset Index</button>
      </div>
      <p class="muted" style="margin-top:8px;">
        Simulated input from local validation folder (not physical camera throughput).
      </p>
    </section>
  </div>

  <section class="card" id="resultCard" style="display:none;">
    <div class="row" style="justify-content:space-between; margin-bottom:10px;">
      <div class="row">
        <span class="badge" id="resState">-</span>
        <span class="mono" id="resName">-</span>
        <span class="muted" id="resSource">-</span>
      </div>
      <span class="muted" id="resTiming">-</span>
    </div>
    <div class="grid-2">
      <div>
        <div class="muted" style="margin-bottom:4px;">Original Image (click to toggle zoom)</div>
        <div class="img-box"><img id="origImg" alt="Original PCB" /></div>
      </div>
      <div>
        <div class="muted" style="margin-bottom:4px;">Annotated Inspection Output (click to toggle zoom)</div>
        <div class="img-box"><img id="annImg" alt="Annotated PCB" /></div>
      </div>
    </div>
    <div class="grid-2" style="margin-top:14px;">
      <div>
        <h2>Class Counts &amp; Detections</h2>
        <div id="classCounts" class="mono" style="margin-bottom:8px;"></div>
        <table>
          <thead><tr><th>Class</th><th>Score</th><th>Band</th><th>Box (xyxy)</th></tr></thead>
          <tbody id="detBody"></tbody>
        </table>
      </div>
      <div>
        <h2>Quality Gate &amp; Stage Timings</h2>
        <div id="qualityBox" class="mono"></div>
        <div id="timingBox" class="mono" style="margin-top:10px;"></div>
      </div>
    </div>
  </section>

  <section class="card">
    <div class="row" style="justify-content:space-between; margin-bottom:10px;">
      <h2 style="margin:0;">Inspection History</h2>
      <div class="row">
        <button class="secondary" type="button" id="prevPage">Prev</button>
        <span class="muted" id="pageInfo">0</span>
        <button class="secondary" type="button" id="nextPage">Next</button>
      </div>
    </div>
    <table>
      <thead>
        <tr><th>ID</th><th>Timestamp (UTC)</th><th>Source</th><th>File</th><th>State</th><th>High</th><th>Review</th><th>Quality</th><th>Total ms</th></tr>
      </thead>
      <tbody id="histBody"></tbody>
    </table>
  </section>
</main>
<script>
let histOffset = 0;
const histLimit = 15;
let replayIndex = 0;

function toggleZoom(el) { el.classList.toggle('zoomed'); }
document.getElementById('origImg').addEventListener('click', e => toggleZoom(e.target));
document.getElementById('annImg').addEventListener('click', e => toggleZoom(e.target));

async function loadHealth() {
  const r = await fetch('/api/health');
  const d = await r.json();
  document.getElementById('sysMeta').textContent =
    `Model: ${d.model_id} (${d.resolution}x${d.resolution}) | Gate: ${d.quality_gate_mode} (${d.quality_calibration_status}) | Hash: ${d.model_hash.slice(0, 12)}...`;
}

function renderInspection(d) {
  document.getElementById('resultCard').style.display = 'block';
  const badge = document.getElementById('resState');
  badge.textContent = d.state;
  badge.className = 'badge state-' + d.state;
  document.getElementById('resName').textContent = `#${d.id} ${d.source_name}`;
  document.getElementById('resSource').textContent = `(${d.source})`;
  const t = d.timings_ms || {};
  document.getElementById('resTiming').textContent = `Total: ${(t.total_ms || 0).toFixed(1)} ms | Inference: ${(t.inference_ms || 0).toFixed(1)} ms`;

  document.getElementById('origImg').src = `/api/inspection/${d.id}/image/original?t=${Date.now()}`;
  document.getElementById('annImg').src = d.has_annotated ? `/api/inspection/${d.id}/image/annotated?t=${Date.now()}` : '';

  const counts = {};
  for (const det of (d.detections || [])) {
    counts[det.class_name] = counts[det.class_name] || {high: 0, review: 0};
    counts[det.class_name][det.band] += 1;
  }
  document.getElementById('classCounts').textContent = Object.keys(counts).length
    ? Object.entries(counts).map(([k, v]) => `${k}: H=${v.high}/R=${v.review}`).join(' | ')
    : 'No retained detections (> 0.25).';

  const detBody = document.getElementById('detBody');
  detBody.innerHTML = '';
  for (const det of (d.detections || [])) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${det.class_name}</td><td>${det.score.toFixed(3)}</td><td>${det.band}</td><td class="mono">[${det.x1.toFixed(1)}, ${det.y1.toFixed(1)}, ${det.x2.toFixed(1)}, ${det.y2.toFixed(1)}]</td>`;
    detBody.appendChild(tr);
  }

  const q = d.quality;
  if (q) {
    const m = q.metrics || {};
    document.getElementById('qualityBox').innerHTML =
      `Status: ${q.gate_status} (mode=${q.gate_mode}, cal=${q.calibration_status})<br>` +
      `Reasons: ${(q.reasons && q.reasons.length) ? q.reasons.join('; ') : 'None'}<br>` +
      `LapVar=${(m.laplacian_var||0).toFixed(1)} | Tenengrad=${(m.tenengrad||0).toFixed(1)} | Mean=${(m.gray_mean||0).toFixed(1)} | Std=${(m.gray_std||0).toFixed(1)}<br>` +
      `Dark%=${(m.pct_dark||0).toFixed(2)} | Bright%=${(m.pct_bright||0).toFixed(2)} | Noise=${(m.noise_proxy||0).toFixed(2)} | DR=${(m.dynamic_range_p95_p5||0).toFixed(1)}`;
  } else {
    document.getElementById('qualityBox').textContent = d.error ? `Error: ${d.error}` : 'No quality data.';
  }
  document.getElementById('timingBox').textContent =
    `Timings (ms): read=${(t.read_ms||0).toFixed(1)}, roi=${(t.roi_ms||0).toFixed(1)}, quality=${(t.quality_ms||0).toFixed(1)}, pre=${(t.preprocess_ms||0).toFixed(1)}, infer=${(t.inference_ms||0).toFixed(1)}, post=${(t.postprocess_ms||0).toFixed(1)}, draw=${(t.draw_ms||0).toFixed(1)}`;
}

async function loadInspection(id) {
  const r = await fetch(`/api/inspection/${id}`);
  if (r.ok) renderInspection(await r.json());
}

async function loadHistory() {
  const r = await fetch(`/api/history?limit=${histLimit}&offset=${histOffset}`);
  const d = await r.json();
  document.getElementById('pageInfo').textContent = `${histOffset + 1}-${Math.min(histOffset + d.items.length, d.total)} of ${d.total}`;
  const body = document.getElementById('histBody');
  body.innerHTML = '';
  for (const row of d.items) {
    const tr = document.createElement('tr');
    tr.style.cursor = 'pointer';
    tr.innerHTML = `<td>${row.id}</td><td class="mono">${row.timestamp.slice(0, 19)}</td><td>${row.source}</td><td>${row.source_name}</td><td><span class="badge state-${row.state}">${row.state}</span></td><td>${row.high_det}</td><td>${row.review_det}</td><td>${row.quality_status || '-'}</td><td>${row.total_ms.toFixed(1)}</td>`;
    tr.addEventListener('click', () => loadInspection(row.id));
    body.appendChild(tr);
  }
}

document.getElementById('uploadForm').addEventListener('submit', async e => {
  e.preventDefault();
  const file = document.getElementById('fileInput').files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('image', file);
  const btn = document.getElementById('inspectBtn');
  btn.disabled = true;
  try {
    const r = await fetch('/api/inspect', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) { alert(d.error || 'Inspection failed'); return; }
    renderInspection(d);
    await loadHistory();
  } finally { btn.disabled = false; }
});

document.getElementById('replayStepBtn').addEventListener('click', async () => {
  const count = parseInt(document.getElementById('replayCount').value || '1', 10);
  const r = await fetch('/api/replay', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ start_index: replayIndex, count: count })
  });
  const d = await r.json();
  if (!r.ok) { alert(d.error || 'Replay failed'); return; }
  replayIndex = d.next_index;
  if (d.last_inspection) renderInspection(d.last_inspection);
  await loadHistory();
});

document.getElementById('replayResetBtn').addEventListener('click', () => { replayIndex = 0; });
document.getElementById('prevPage').addEventListener('click', () => { histOffset = Math.max(0, histOffset - histLimit); loadHistory(); });
document.getElementById('nextPage').addEventListener('click', () => { histOffset += histLimit; loadHistory(); });

loadHealth();
loadHistory();
</script>
</body>
</html>
"""


class DashboardContext:
    """Shared application state for the HTTP server."""

    def __init__(
        self,
        service: PCBInspectionService,
        store: InspectionStore,
        replay_dir: Path = DEFAULT_VAL_DIR,
    ) -> None:
        self.service = service
        self.store = store
        self.replay_dir = replay_dir
        self.replay_manifest = (
            build_deterministic_manifest(replay_dir) if replay_dir.exists() else []
        )


def make_handler(ctx: DashboardContext):
    class PCBRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, content_type: str, body: bytes, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/":
                self._send_bytes(200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
                return

            if path == "/api/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model_id": ctx.service.model_id,
                        "model_hash": ctx.service.model_hash,
                        "resolution": int(ctx.service.engine.size),
                        "quality_gate_mode": ctx.service.quality_config.mode,
                        "quality_calibration_status": ctx.service.quality_config.status,
                        "replay_images_available": len(ctx.replay_manifest),
                    },
                )
                return

            if path == "/api/history":
                qs = parse_qs(parsed.query)
                try:
                    limit = int(qs.get("limit", ["25"])[0])
                    offset = int(qs.get("offset", ["0"])[0])
                except ValueError:
                    self._send_json(400, {"error": "Invalid pagination parameters."})
                    return
                self._send_json(200, ctx.store.list_history(limit=limit, offset=offset))
                return

            if path == "/api/export":
                csv_text = ctx.store.export_csv()
                self._send_bytes(
                    200,
                    "text/csv; charset=utf-8",
                    csv_text.encode("utf-8"),
                    {"Content-Disposition": 'attachment; filename="pcb_inspections.csv"'},
                )
                return

            m_img = re.fullmatch(r"/api/inspection/(\d+)/image/(original|annotated)", path)
            if m_img:
                insp_id = int(m_img.group(1))
                kind = m_img.group(2)
                img_bytes = ctx.store.get_image_bytes(insp_id, kind)
                if img_bytes is None:
                    self._send_json(404, {"error": "Image not found."})
                    return
                self._send_bytes(200, "image/png", img_bytes)
                return

            m_detail = re.fullmatch(r"/api/inspection/(\d+)", path)
            if m_detail:
                insp_id = int(m_detail.group(1))
                rec = ctx.store.get_inspection(insp_id)
                if rec is None:
                    self._send_json(404, {"error": "Inspection not found."})
                    return
                self._send_json(200, rec)
                return

            self._send_json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header."})
                return

            if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
                self._send_json(
                    413 if content_length > MAX_UPLOAD_BYTES else 400,
                    {"error": f"Request body must be between 1 and {MAX_UPLOAD_BYTES} bytes."},
                )
                return

            if path == "/api/inspect":
                self._handle_inspect(content_length)
                return

            if path == "/api/replay":
                self._handle_replay(content_length)
                return

            self._send_json(404, {"error": "Not found."})

        def _handle_inspect(self, content_length: int) -> None:
            ctype = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in ctype:
                self._send_json(400, {"error": "Expected multipart/form-data upload."})
                return

            raw_body = self.rfile.read(content_length)
            env = {
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": ctype,
                "CONTENT_LENGTH": str(len(raw_body)),
            }
            form = cgi.FieldStorage(fp=io.BytesIO(raw_body), environ=env, keep_blank_values=True)
            if "image" not in form:
                self._send_json(400, {"error": "Missing 'image' form field."})
                return

            field = form["image"]
            raw_filename = Path(getattr(field, "filename", None) or "upload.png").name
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_filename)[:120] or "upload.png"
            file_bytes = field.file.read()
            if not file_bytes:
                self._send_json(400, {"error": "Uploaded file is empty."})
                return

            arr = np.frombuffer(file_bytes, dtype=np.uint8)
            image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if image is None:
                self._send_json(400, {"error": "Unsupported or corrupted image format."})
                return
            if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
                self._send_json(413, {"error": "Image pixel count exceeds safety limit."})
                return

            roi_spec = None
            if "roi_json" in form and form["roi_json"].value.strip():
                try:
                    roi_spec = ROISpec.from_dict(json.loads(form["roi_json"].value))
                except Exception:
                    self._send_json(400, {"error": "Invalid roi_json specification."})
                    return

            result, annotated = ctx.service.inspect_image(
                image=image,
                source="upload",
                source_name=safe_name,
                roi_spec=roi_spec,
                render_annotated=True,
            )
            insp_id = ctx.store.save_inspection(result, image, annotated, save_images=True)
            stored = ctx.store.get_inspection(insp_id)
            self._send_json(200, stored)

        def _handle_replay(self, content_length: int) -> None:
            if not ctx.replay_manifest:
                self._send_json(404, {"error": "No validation replay dataset available locally."})
                return
            raw = self.rfile.read(content_length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send_json(400, {"error": "Invalid JSON body."})
                return

            start_idx = int(body.get("start_index", 0)) % len(ctx.replay_manifest)
            count = max(1, min(int(body.get("count", 1)), 20))

            last_stored = None
            processed = 0
            idx = start_idx
            for _ in range(count):
                img_path = ctx.replay_manifest[idx]
                result, orig, ann = ctx.service.inspect_file(
                    img_path,
                    source="dataset_replay",
                    render_annotated=True,
                )
                insp_id = ctx.store.save_inspection(result, orig, ann, save_images=True)
                last_stored = ctx.store.get_inspection(insp_id)
                idx = (idx + 1) % len(ctx.replay_manifest)
                processed += 1

            self._send_json(
                200,
                {
                    "processed": processed,
                    "next_index": idx,
                    "last_inspection": last_stored,
                },
            )

    return PCBRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    threads: int = 4,
    db_path: Path | str = DEFAULT_DB_PATH,
    quality_config: QualityGateConfig | None = None,
) -> ThreadingHTTPServer:
    service = PCBInspectionService(
        model_path=model_path,
        threads=threads,
        quality_config=quality_config,
    )
    store = InspectionStore(db_path=db_path)
    ctx = DashboardContext(service=service, store=store)
    return ThreadingHTTPServer((host, port), make_handler(ctx))


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch local PCB inspection dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--quality-config", type=Path, default=None)
    args = parser.parse_args()

    q_cfg = (
        QualityGateConfig.from_json(args.quality_config)
        if args.quality_config is not None
        else QualityGateConfig.disabled()
    )
    server = create_server(
        host=args.host,
        port=args.port,
        model_path=args.model,
        threads=args.threads,
        db_path=args.db_path,
        quality_config=q_cfg,
    )
    print(f"Dashboard listening on http://{args.host}:{args.port} (localhost only)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

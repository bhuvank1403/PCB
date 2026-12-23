"""Localhost web dashboard and HTTP API for PCB inspection (stdlib ThreadingHTTPServer)."""

from __future__ import annotations

import argparse
from email import policy
from email.parser import BytesParser
import json
import logging
import platform
import re
import threading
from time import perf_counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import psutil
from PIL import Image, UnidentifiedImageError
from io import BytesIO

from pcb_batch_replay import DEFAULT_VAL_DIR, build_deterministic_manifest
from dataclasses import asdict
from pcb_camera import ContinuousCamera, CameraConfig, CameraUnavailable, inspect_camera
from pcb_inspection import DEFAULT_MODEL_PATH, PCBInspectionService
from pcb_quality import QualityGateConfig
from pcb_roi import ROISpec
from pcb_storage import InspectionStore, StorageFullError


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "runtime_data" / "pcb_inspections.sqlite3"
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096
REQUEST_TIMEOUT_SECONDS = 10


def parse_upload(content_type: str, body: bytes) -> dict:
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n" + body
    )
    if (message.get_content_type() != "multipart/form-data" or not message.is_multipart()
            or message.defects or message["Content-Type"].defects
            or not re.fullmatch(r"[ -~]{1,70}", message.get_boundary() or "")):
        raise ValueError("Malformed multipart upload.")
    fields = {}
    for part in message.iter_parts():
        headers = part.get_all("Content-Disposition", [])
        name = part.get_param("name", header="Content-Disposition")
        if (part.defects or part.is_multipart() or len(headers) != 1 or headers[0].defects
                or part.get_content_disposition() != "form-data"
                or part.get("Content-Transfer-Encoding") is not None
                or name not in {"image", "roi_json"} or name in fields):
            raise ValueError("Invalid or duplicate upload field.")
        fields[name] = (part.get_filename(), part.get_payload(decode=True))
    if "image" not in fields or not all(fields["image"]):
        raise ValueError("An image file is required.")
    return fields


class BoundedServer(ThreadingHTTPServer):
    daemon_threads = False
    context = None

    def server_close(self):
        super().server_close()
        if self.context and self.context.stream:
            self.context.stream.stop()
            if self.context.stream.error:
                logging.error("Camera session: %s", self.context.stream.error)

    def __init__(self, address, handler):
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(address, handler)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        request.settimeout(REQUEST_TIMEOUT_SECONDS)
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


DASHBOARD_HTML = r"""<!DOCTYPE html>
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
  .table-wrap { overflow-x: auto; }
  #preview { max-width: 100%; max-height: 220px; margin-top: 12px; }
  #qualityBox, #analytics, #sysMeta { white-space: pre-line; overflow-wrap: anywhere; }
  #operationStatus { min-height: 1.5em; }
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
        <input type="file" id="fileInput" name="image" accept=".png,.jpg,.jpeg,.bmp,.webp,.tif,.tiff" required />
        <button type="submit" id="inspectBtn">Run Inspection</button>
        <label>ROI <select id="roiMode"><option value="">Default</option><option value="pixel">Pixels</option><option value="normalized">Normalized</option></select></label>
        <div id="roiFields" hidden>
          <label>X <input type="number" id="roiX" step="any" value="0"></label>
          <label>Y <input type="number" id="roiY" step="any" value="0"></label>
          <label>Width <input type="number" id="roiWidth" step="any"></label>
          <label>Height <input type="number" id="roiHeight" step="any"></label>
        </div>
      </form>
      <img id="preview" alt="Selected PCB preview" hidden>
      <p class="muted" style="margin-top:8px;">
        Single-image inspection (max 16 MB). <span id="policy"></span> Scores are uncalibrated. Optical results cannot certify a board.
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
  <button type="button" id="cameraBtn" hidden>Capture Physical Camera Frame</button>
  <span id="streamControls" hidden>
    <button type="button" id="streamStart">Start continuous</button>
    <button type="button" id="streamStop" disabled>Stop and flush</button>
  </span>
  <div class="mono" id="streamInfo" role="status" style="white-space:pre-line"></div>
  <p id="operationStatus" role="status" aria-live="polite"></p>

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
        <p id="roiInfo" class="mono"></p>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>Inspection Analytics</h2>
    <div id="analytics"></div>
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
    <form id="historyFilters" class="row">
      <input name="search" type="search" aria-label="Search filenames" placeholder="Search filenames">
      <select name="state" aria-label="Inspection state"><option value="">All states</option></select>
      <select name="source" aria-label="Inspection source"><option value="">All sources</option></select>
      <select name="defect" aria-label="Defect class"><option value="">All classes</option></select>
      <button type="submit">Filter</button>
    </form>
    <div class="table-wrap"><table>
      <thead>
        <tr><th>ID</th><th>Timestamp (UTC)</th><th>Source</th><th>File</th><th>State</th><th>High</th><th>Review</th><th>Quality</th><th>Total ms</th></tr>
      </thead>
      <tbody id="histBody"></tbody>
    </table></div>
  </section>
</main>
<script>
let histOffset = 0;
const histLimit = 15;
let replayIndex = 0;
let busy = false;
let replayAvailable = false;
const byId = id => document.getElementById(id);
const states = ['DEFECT_FLAGGED', 'REVIEW_REQUIRED', 'REACQUIRE_REQUIRED', 'NO_DEFECT_DETECTED', 'ERROR'];
const classes = ['open', 'short', 'mousebite', 'spur', 'copper', 'pin-hole', 'open_circuit', 'short_circuit', 'spurious_copper', 'missing_pad'];
const sources = {upload: 'Image upload', dataset_replay: 'Dataset replay', simulated_camera: 'Simulated camera', physical_camera: 'Physical camera'};
const filters = byId('historyFilters');
for (const [name, values] of Object.entries({state: states, source: Object.keys(sources), defect: classes})) {
  for (const value of values) filters.elements[name].add(new Option(sources[value] || value, value));
}
let previewUrl;
byId('fileInput').addEventListener('change', e => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = e.target.files[0] ? URL.createObjectURL(e.target.files[0]) : null;
  byId('preview').hidden = !previewUrl;
  if (previewUrl) byId('preview').src = previewUrl;
  else byId('preview').removeAttribute('src');
});
byId('roiMode').addEventListener('change', e => { byId('roiFields').hidden = !e.target.value; });
function appendRow(body, values) {
  const row = body.insertRow();
  for (const value of values) row.insertCell().textContent = value;
  return row;
}
function setBusy(value) {
  busy = value;
  byId('inspectBtn').disabled = value;
  byId('replayStepBtn').disabled = value || !replayAvailable;
  byId('replayResetBtn').disabled = value || !replayAvailable;
  byId('cameraBtn').disabled = value;
}

function toggleZoom(el) { el.classList.toggle('zoomed'); }
document.getElementById('origImg').addEventListener('click', e => toggleZoom(e.target));
document.getElementById('annImg').addEventListener('click', e => toggleZoom(e.target));

async function loadHealth() {
  const r = await fetch('/api/health');
  const d = await r.json();
  replayAvailable = d.replay_images_available > 0;
  byId('policy').textContent = d.profile === 'R2'
    ? 'R2 exploratory scores > 0.25 require review. Quality thresholds are unvalidated.'
    : 'M2 high > 0.55, review > 0.25 through 0.55.';
  byId('cameraBtn').hidden = !d.camera_configured;
  setBusy(busy);
  document.getElementById('sysMeta').textContent =
    `${d.status} · ${d.platform} · ${d.threads} CPU threads | ${d.profile} / ${d.classes.length} classes | ${d.model_id} · ${d.resolution}×${d.resolution} | Quality gate ${d.quality_gate_mode}\nSHA-256 ${d.model_hash}\nImage upload · Dataset replay (${d.replay_images_available} images) · ${d.camera}${d.storage.warning ? ' · Storage budget nearly full' : ''}`;
}

function renderInspection(d) {
  document.getElementById('resultCard').style.display = 'block';
  const badge = document.getElementById('resState');
  badge.textContent = d.state;
  badge.className = 'badge state-' + d.state;
  document.getElementById('resName').textContent = `#${d.id} ${d.source_name} | ${d.model_id} (${d.resolution})`;
  document.getElementById('resSource').textContent = sources[d.source] || d.source;
  const t = d.timings_ms || {};
  document.getElementById('resTiming').textContent = [
    Number.isFinite(t.application_ms) && `Application ${t.application_ms.toFixed(1)} ms`,
    Number.isFinite(t.total_ms) && `Inspection ${t.total_ms.toFixed(1)} ms`,
    Number.isFinite(t.inference_ms) && `Inference ${t.inference_ms.toFixed(1)} ms`
  ].filter(Boolean).join(' · ');

  for (const [id, kind] of [['origImg', 'original'], ['annImg', 'annotated']]) {
    const image = byId(id);
    if (d['has_' + kind]) image.src = `/api/inspection/${d.id}/image/${kind}`;
    else image.removeAttribute('src');
    image.hidden = !d['has_' + kind];
  }

  const counts = {};
  for (const det of (d.detections || [])) {
    counts[det.class_name] = counts[det.class_name] || {high: 0, review: 0};
    counts[det.class_name][det.band] += 1;
  }
  document.getElementById('classCounts').textContent = Object.keys(counts).length
    ? Object.entries(counts).map(([k, v]) => `${k}: H=${v.high}/R=${v.review}`).join(' | ')
    : 'No retained detections (> 0.25).';

  const detBody = document.getElementById('detBody');
  detBody.replaceChildren();
  for (const det of (d.detections || [])) {
    appendRow(detBody, [det.class_name, det.score.toFixed(3), det.band,
      [det.x1, det.y1, det.x2, det.y2].map(n => n.toFixed(1)).join(', ')]);
  }

  const q = d.quality;
  if (q) {
    const m = q.metrics || {};
    byId('qualityBox').textContent = [d.error, q.calibration_status, q.gate_status, ...(q.reasons || []),
      ...Object.entries(m).map(([name, value]) => `${name} ${value.toFixed(2)}`)].join('\n');
  } else {
    document.getElementById('qualityBox').textContent = d.error ? `Error: ${d.error}` : 'No quality data.';
  }
  document.getElementById('timingBox').textContent =
    Object.entries(t).filter(([, n]) => Number.isFinite(n)).map(([name, n]) => `${name} ${n.toFixed(2)}`).join(' · ');
  byId('roiInfo').textContent = d.roi ? `ROI ${d.roi.width}×${d.roi.height} at (${d.roi.x1}, ${d.roi.y1})` : 'ROI unavailable';
  if (d.state === 'NO_DEFECT_DETECTED') byId('resSource').textContent += ' · Visual result only';
}

async function loadInspection(id) {
  const r = await fetch(`/api/inspection/${id}`);
  if (r.ok) renderInspection(await r.json());
}

async function loadHistory() {
  const query = new URLSearchParams(new FormData(filters));
  query.set('limit', histLimit);
  query.set('offset', histOffset);
  const r = await fetch('/api/history?' + query);
  const d = await r.json();
  byId('pageInfo').textContent = d.items.length ? `${histOffset + 1}–${histOffset + d.items.length} of ${d.total}` : '0 results';
  byId('prevPage').disabled = histOffset === 0;
  byId('nextPage').disabled = histOffset + d.items.length >= d.total;
  const body = document.getElementById('histBody');
  body.replaceChildren();
  for (const row of d.items) {
    const tr = appendRow(body, ['', row.timestamp.slice(0, 19), sources[row.source] || row.source,
      row.source_name + " / " + row.model_id, row.state, row.high_det, row.review_det, row.quality_status || '—', row.total_ms.toFixed(1)]);
    const open = document.createElement('button');
    open.textContent = '#' + row.id;
    open.addEventListener('click', () => loadInspection(row.id));
    tr.cells[0].append(open);
  }
  const data = await (await fetch('/api/analytics')).json();
  byId('analytics').textContent = [
    `${data.model} | ${data.inspection_count} inspections · ${data.bands.high || 0} high-confidence detections · ${data.states.REVIEW_REQUIRED || 0} review-required inspections`,
    data.labels.map(name => `${name} ${data.classes[name] || 0}`).join(' · '),
    states.map(name => `${name} ${data.states[name] || 0}`).join(' · '),
    'Recent latency (ms) ' + data.recent.filter(row => row.total_ms !== null).map(row => row.total_ms.toFixed(1)).join(' → ')
  ].join('\n');
}
filters.addEventListener('submit', e => { e.preventDefault(); histOffset = 0; loadHistory(); });

async function operate(message, action) {
  if (busy) return;
  setBusy(true);
  byId('operationStatus').textContent = message;
  try { byId('operationStatus').textContent = await action(); }
  catch (error) { byId('operationStatus').textContent = error.message; }
  finally { setBusy(false); }
}

document.getElementById('uploadForm').addEventListener('submit', async e => {
  e.preventDefault();
  const file = document.getElementById('fileInput').files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('image', file);
  if (byId('roiMode').value) {
    const roi = {normalized: byId('roiMode').value === 'normalized'};
    for (const name of ['x', 'y', 'width', 'height']) {
      roi[name] = byId('roi' + name[0].toUpperCase() + name.slice(1)).valueAsNumber;
    }
    fd.append('roi_json', JSON.stringify(roi));
  }
  await operate('Inspecting uploaded image…', async () => {
    const r = await fetch('/api/inspect', { method: 'POST', body: fd });
    const d = await r.json();
    if (d.id) renderInspection(d);
    await loadHistory();
    if (!r.ok) throw new Error(d.error || 'Inspection failed');
    return 'Inspection recorded.';
  });
});

document.getElementById('replayStepBtn').addEventListener('click', async () => {
  const input = byId('replayCount');
  if (!input.reportValidity()) return;
  const count = input.valueAsNumber;
  await operate(`Replaying 0 of ${count} frames…`, async () => {
  let processed = 0;
  let replaySeconds = 0;
  for (; processed < count; processed++) {
  const r = await fetch('/api/replay', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ start_index: replayIndex, count: 1 })
  });
  const d = await r.json();
  if (d.last_inspection) renderInspection(d.last_inspection);
  if (!r.ok) throw new Error(d.error || d.last_inspection?.error || 'Replay failed');
  replayIndex = d.next_index;
  replaySeconds += d.processed / d.measured_fps;
  byId('operationStatus').textContent = `Replayed ${processed + 1} of ${count} frames…`;
  }
  await loadHistory();
  return `Replayed ${processed} frames · ${(processed / replaySeconds).toFixed(2)} server FPS.`;
  });
});

document.getElementById('replayResetBtn').addEventListener('click', () => { replayIndex = 0; });
byId('cameraBtn').addEventListener('click', () => operate('Capturing a physical camera frame…', async () => {
  const response = await fetch('/api/camera', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'});
  const result = await response.json();
  if (result.id) renderInspection(result);
  await loadHistory();
  if (!response.ok) throw new Error(result.error || 'Camera capture failed');
  return ['Camera inspection recorded.', ...(result.camera_warnings || [])].join(' ');
}));
document.getElementById('prevPage').addEventListener('click', () => { histOffset = Math.max(0, histOffset - histLimit); loadHistory(); });
document.getElementById('nextPage').addEventListener('click', () => { histOffset += histLimit; loadHistory(); });

let lastCameraId = null;
async function streamStatus() {
  const info = byId('streamInfo');
  try {
    const d = await (await fetch('/api/camera/status')).json();
    const s = d.session;
    byId('streamControls').hidden = !d.config;
    byId('streamStart').disabled = !!s?.running;
    byId('streamStop').disabled = !s?.running;
    const fields = ['Retention ' + d.retention + ' | Continuous archive depth ' + d.depth];
    if (d.config) fields.push(Object.entries(d.config).filter(([k,v]) => v !== null).map(([k,v]) => k+' '+v).join(' | '));
    const ms = n => Number.isFinite(n) ? n.toFixed(1)+' ms' : 'n/a';
    if (s) {
      fields.push([s.error || (s.running ? 'Running' : 'Stopped'), ...s.warnings].join(' | '),
        'Capture '+s.capture_fps.toFixed(2)+' FPS | Archived '+s.completed_fps.toFixed(2)+' FPS | Dropped '+s.dropped,
        'Storage '+s.storage_state+' | Pending '+s.pending+' | Completed '+s.completed+' | Failed '+s.failed,
        'Capture '+ms(s.timings.capture_ms)+' | Inference '+ms(s.timings.inference_ms)+
        ' | Render '+ms(s.timings.draw_ms)+' | Persistence '+ms(s.persistence_ms));
    }
    info.textContent = fields.join('\n');
    if (s?.last_id && lastCameraId !== s.last_id) {
      lastCameraId = s.last_id;
      await loadInspection(lastCameraId);
      await loadHistory();
    }
    if (d.config) setTimeout(streamStatus, 1500);
  } catch (e) {
    info.textContent = 'Camera status unavailable: '+e.message;
    setTimeout(streamStatus, 3000);
  }
}
for (const action of ['start','stop']) {
  const button = byId(action === 'start' ? 'streamStart' : 'streamStop');
  button.onclick = () => operate('Camera '+action, async () => {
    const response = await fetch('/api/camera/'+action, {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
    const data = await response.json();
    if (!response.ok || data.error) throw Error(data.error || 'Camera request failed');
    return action === 'start' ? 'Camera start requested' : 'Camera stopped and archive flushed';
  });
}
streamStatus();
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
        camera_config: CameraConfig | None = None,
    ) -> None:
        self.service = service
        self.store = store
        self.replay_dir = replay_dir
        self.operation = threading.Lock()
        self.camera_config = camera_config
        self.stream = None
        self.depth = 0
        self.replay_manifest = (
            build_deterministic_manifest(replay_dir) if replay_dir.is_dir() else []
        )


def make_handler(ctx: DashboardContext):
    class PCBRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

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

        def _read_body(self, length: int) -> bytes:
            deadline = perf_counter() + REQUEST_TIMEOUT_SECONDS
            body = bytearray()
            try:
                while len(body) < length:
                    remaining = deadline - perf_counter()
                    if remaining <= 0:
                        raise TimeoutError
                    self.connection.settimeout(remaining)
                    chunk = self.rfile.read1(min(65536, length - len(body)))
                    if not chunk:
                        raise ValueError("Incomplete request body.")
                    body.extend(chunk)
            finally:
                self.connection.settimeout(REQUEST_TIMEOUT_SECONDS)
            return bytes(body)

        def parse_request(self) -> bool:
            if not super().parse_request():
                return False
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if (len(self.headers.get_all("Host", [])) != 1
                    or not re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::[0-9]+)?", host, re.I)
                    or (origin is not None and origin != f"http://{host}")):
                self._send_json(403, {"error": "Local requests only."})
                return False
            return True

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/":
                self._send_bytes(200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
                return

            if path == "/api/camera/status":
                stream = ctx.stream
                self._send_json(200, dict(config=asdict(ctx.camera_config) if ctx.camera_config else None,
                                          retention=ctx.store.retention, depth=ctx.depth,
                                          session=stream.status() if stream else None))
                return

            if path == "/api/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "platform": platform.platform(),
                        "threads": ctx.service.threads,
                        "busy": ctx.operation.locked(),
                        "camera": "Physical camera configured (availability checked on capture)" if ctx.camera_config else "Physical camera disabled",
                        "camera_configured": ctx.camera_config is not None,
                        "storage": ctx.store.storage_status(),
                        "profile": ctx.service.profile, "classes": list(ctx.service.engine.names.values()),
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
                try:
                    qs = parse_qs(parsed.query, max_num_fields=6)
                    if any(len(values) != 1 or len(values[0]) > 200 for values in qs.values()):
                        raise ValueError
                    limit = int(qs.get("limit", ["25"])[0])
                    offset = int(qs.get("offset", ["0"])[0])
                    if not 1 <= limit <= 200 or not 0 <= offset <= 2**63 - 1:
                        raise ValueError
                except ValueError:
                    self._send_json(400, {"error": "Invalid pagination parameters."})
                    return
                filters = {key: qs[key][0] for key in ("search", "state", "source", "defect") if key in qs}
                self._send_json(200, ctx.store.list_history(limit=limit, offset=offset, **filters))
                return

            if path == "/api/analytics":
                self._send_json(200, dict(ctx.store.analytics(ctx.service.model_hash),
                                          labels=list(ctx.service.engine.names.values()), model=ctx.service.model_id))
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

            m_img = re.fullmatch(r"/api/inspection/([0-9]{1,18})/image/(original|annotated)", path)
            if m_img:
                insp_id = int(m_img.group(1))
                kind = m_img.group(2)
                img_bytes = ctx.store.get_image_bytes(insp_id, kind)
                if img_bytes is None:
                    self._send_json(404, {"error": "Image not found."})
                    return
                self._send_bytes(200, "image/png", img_bytes)
                return

            m_detail = re.fullmatch(r"/api/inspection/([0-9]{1,18})", path)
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
                if len(self.headers.get_all("Content-Length", [])) != 1 or self.headers.get("Transfer-Encoding"):
                    raise ValueError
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

            handler = {"/api/inspect": self._handle_inspect, "/api/replay": self._handle_replay,
                       "/api/camera/start": self._stream, "/api/camera/stop": self._stream,
                       "/api/camera": self._handle_camera}.get(path)
            if handler is None or not ctx.operation.acquire(blocking=False):
                # Avoid Windows resetting the response on close with unread control data.
                if content_length <= 4096:
                    try:
                        self._read_body(content_length)
                    except (ValueError, OSError):
                        return
                if handler is None:
                    self._send_json(404, {"error": "Not found."})
                else:
                    self._send_json(409, {"error": "An inspection or replay is already running."})
                return
            try:
                if ctx.stream and ctx.stream.worker.is_alive() and path != "/api/camera/stop":
                    if content_length <= 4096:
                        self._read_body(content_length)
                    self._send_json(409, {"error": "Stop continuous inspection first."})
                    return
                handler(content_length)
            except TimeoutError:
                self._send_json(408, {"error": "Request timed out."})
            except StorageFullError as exc:
                self._send_json(507, {"error": str(exc)})
            except CameraUnavailable as exc:
                self._send_json(503, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception:
                logging.exception("Inspection request failed")
                self._send_json(500, {"error": "Inspection request failed.", "state": "ERROR"})
            finally:
                ctx.operation.release()

        def _handle_inspect(self, content_length: int) -> None:
            ctype = self.headers.get("Content-Type", "")
            raw_body = self._read_body(content_length)
            try:
                form = parse_upload(ctype, raw_body)
            except RecursionError as exc:
                raise ValueError("Multipart nesting is too deep.") from exc
            filename, file_bytes = form["image"]
            raw_filename = Path(filename.replace("\\", "/")).name
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_filename)[:120] or "upload.png"
            try:
                with Image.open(BytesIO(file_bytes), formats=["JPEG", "PNG", "BMP", "WEBP", "TIFF"]) as header:
                    if header.width * header.height > MAX_IMAGE_PIXELS or max(header.size) > 8192:
                        self._send_json(413, {"error": "Image dimensions exceed safety limits."})
                        return
                image = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            except Image.DecompressionBombError:
                self._send_json(413, {"error": "Image dimensions exceed safety limits."})
                return
            except (UnidentifiedImageError, OSError, cv2.error):
                image = None
            if image is None:
                self._send_json(400, {"error": "Unsupported or corrupted image format."})
                return
            if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
                self._send_json(413, {"error": "Image pixel count exceeds safety limit."})
                return

            roi_spec = None
            if "roi_json" in form and form["roi_json"][1].strip():
                try:
                    roi_spec = ROISpec.from_dict(json.loads(form["roi_json"][1]))
                except (ValueError, TypeError, KeyError, AttributeError):
                    self._send_json(400, {"error": "Invalid roi_json specification."})
                    return

            result, annotated = ctx.service.inspect_image(
                image=image,
                source="upload",
                source_name=safe_name,
                roi_spec=roi_spec,
                render_annotated=True,
            )
            stored = self._record(result, image, annotated)
            self._send_json(422 if result["state"] == "ERROR" else 200, stored)

        def _record(self, result, original, annotated):
            start = perf_counter()
            inspection_id = ctx.store.save_inspection(result, original, annotated)
            storage_ms = (perf_counter() - start) * 1000
            stored = ctx.store.get_inspection(inspection_id)
            stored["storage_state"] = "completed"
            timings = stored["timings_ms"]
            timings["storage_ms"] = storage_ms
            timings["application_ms"] = timings["total_ms"] + storage_ms
            timings["sampled_rss_mib"] = psutil.Process().memory_info().rss / (1024 ** 2)
            return stored

        def _stream(self, content_length):
            if content_length > 32 or self._read_body(content_length).strip() != b"{}":
                raise ValueError("Expected empty JSON object")
            if not ctx.camera_config:
                raise CameraUnavailable("Physical camera is disabled.")
            if urlparse(self.path).path.endswith("/start"):
                ctx.stream = ContinuousCamera(ctx.service, ctx.camera_config, ctx.store, ctx.depth)
                ctx.stream.start()
            elif ctx.stream:
                ctx.stream.stop()
            self._send_json(200, ctx.stream.status() if ctx.stream else {})

        def _handle_camera(self, content_length: int) -> None:
            if ctx.camera_config is None:
                if content_length <= 32:
                    self._read_body(content_length)
                raise CameraUnavailable("Physical camera is disabled.")
            if content_length > 32:
                self._send_json(413, {"error": "Camera body exceeds 32 bytes."})
                return
            body = self._read_body(content_length)
            if body.strip() != b"{}":
                raise ValueError("Camera capture requires an empty JSON object.")
            result, original, annotated, warnings = inspect_camera(ctx.service, ctx.camera_config)
            stored = self._record(result, original, annotated)
            stored["camera_warnings"] = warnings
            self._send_json(422 if result["state"] == "ERROR" else 200, stored)

        def _handle_replay(self, content_length: int) -> None:
            if content_length > 4096:
                self._send_json(413, {"error": "Replay body exceeds 4096 bytes."})
                return
            raw = self._read_body(content_length)
            if not ctx.replay_manifest:
                self._send_json(404, {"error": "No validation replay dataset available locally."})
                return
            try:
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict) or body.keys() - {"start_index", "count"}:
                    raise ValueError
                start_idx = body.get("start_index", 0)
                count = body.get("count", 1)
                if (type(start_idx) is not int or not 0 <= start_idx < len(ctx.replay_manifest)
                        or type(count) is not int or not 1 <= count <= 20):
                    raise ValueError
            except (ValueError, RecursionError):
                self._send_json(400, {"error": "Invalid JSON body."})
                return

            last_stored = None
            processed = 0
            idx = start_idx
            started = perf_counter()
            for _ in range(count):
                img_path = ctx.replay_manifest[idx]
                result, orig, ann = ctx.service.inspect_file(
                    img_path,
                    source="dataset_replay",
                    render_annotated=True,
                )
                last_stored = self._record(result, orig, ann)
                idx = (idx + 1) % len(ctx.replay_manifest)
                processed += 1
                if result["state"] == "ERROR":
                    break

            self._send_json(
                422 if last_stored["state"] == "ERROR" else 200,
                {
                    "processed": processed,
                    "next_index": idx,
                    "last_inspection": last_stored,
                    "measured_fps": processed / (perf_counter() - started),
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
    replay_dir: Path = DEFAULT_VAL_DIR,
    storage_max_bytes: int = 1024 ** 3,
    roi_spec: ROISpec | None = None,
    camera_config: CameraConfig | None = None,
    profile: str | None = None,
    retention="both", compression=None, archive_depth=0,
) -> ThreadingHTTPServer:
    if type(archive_depth) is not int or not 0 <= archive_depth <= 8:
        raise ValueError("Invalid archive depth")
    if host not in {"localhost", "127.0.0.1"}:
        raise ValueError("The dashboard requires a loopback bind address.")
    service = PCBInspectionService(
        model_path=model_path, profile=profile,
        threads=threads,
        quality_config=quality_config,
        roi_spec=roi_spec,
    )
    store = InspectionStore(db_path=db_path, max_bytes=storage_max_bytes,
                            retention=retention, compression=compression)
    ctx = DashboardContext(service=service, store=store, replay_dir=replay_dir, camera_config=camera_config)
    ctx.depth = archive_depth
    server = BoundedServer((host, port), make_handler(ctx))
    server.context = ctx
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch local PCB inspection dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--quality-config", type=Path, default=None)
    parser.add_argument("--storage-max-bytes", type=int, default=1024 ** 3)
    parser.add_argument("--roi-json")
    args = parser.parse_args()

    try:
        server = create_server(
            host=args.host,
            port=args.port,
            model_path=args.model,
            threads=args.threads,
            db_path=args.db_path,
            quality_config=QualityGateConfig.from_json(args.quality_config) if args.quality_config else None,
            storage_max_bytes=args.storage_max_bytes,
            roi_spec=ROISpec.from_dict(json.loads(args.roi_json)) if args.roi_json else None,
        )
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Dashboard startup failed: {exc}\n")
    print(f"Dashboard listening on http://{args.host}:{args.port} (localhost only)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

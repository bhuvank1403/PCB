"""Optional Windows headless Edge smoke test using a fresh dashboard and browser profile."""
import argparse
import base64
from pathlib import Path
import subprocess
import tempfile
import threading
from unittest.mock import patch

from pcb_batch_replay import DEFAULT_VAL_DIR
from pcb_dashboard import DASHBOARD_HTML
from pcb_dashboard import create_server


INTERACTIONS = """
<script>
function waitFor(predicate) {
  return new Promise(resolve => {
    const observer = new MutationObserver(check);
    function check() {
      if (predicate()) { observer.disconnect(); resolve(); }
    }
    observer.observe(document.body, {childList: true, subtree: true, attributes: true});
    check();
  });
}
window.addEventListener('load', async () => {
  await waitFor(() => byId('analytics').textContent.includes('0 inspections') && replayAvailable);
  const data = Uint8Array.from(atob('BASE64_IMAGE'), byte => byte.charCodeAt(0));
  const transfer = new DataTransfer();
  transfer.items.add(new File([data], 'browser-test.jpg', {type: 'image/jpeg'}));
  byId('fileInput').files = transfer.files;
  byId('fileInput').dispatchEvent(new Event('change'));
  if (byId('preview').hidden) throw Error('Upload preview did not appear');
  byId('roiMode').value = 'pixel';
  byId('roiMode').dispatchEvent(new Event('change'));
  byId('roiWidth').value = '480';
  byId('roiHeight').value = '480';
  byId('uploadForm').requestSubmit();
  await waitFor(() => byId('operationStatus').textContent === 'Inspection recorded.');
  if (!byId('roiInfo').textContent.includes('480×480')) throw Error('ROI was not applied');
  byId('origImg').click();
  if (!byId('origImg').classList.contains('zoomed')) throw Error('Zoom did not activate');
  const artifact = await fetch(byId('annImg').src);
  if (!artifact.ok || artifact.headers.get('content-type') !== 'image/png') throw Error('Annotated image unavailable');
  byId('replayStepBtn').click();
  await waitFor(() => byId('operationStatus').textContent.startsWith('Replayed 1 frames ·'));
  if (!byId('analytics').textContent.includes('2 inspections')) throw Error('Replay missing from analytics');
  filters.elements.search.value = 'browser-test';
  filters.requestSubmit();
  await waitFor(() => byId('pageInfo').textContent === '1–1 of 1');
  const download = await fetch('/api/export');
  if (!(await download.text()).includes('browser-test.jpg')) throw Error('Inspection missing from CSV');
  document.body.setAttribute('data-pcb-browser-check', 'pass');
});
</script>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("browser", type=Path)
    parser.add_argument("--interactions", action="store_true")
    parser.add_argument("--r2", action="store_true")
    parser.add_argument("--serve-test", action="store_true")
    args = parser.parse_args()
    model = Path("domain_adaptation_results/R2_onnx_optimization/R2_FP32_800.onnx" if args.r2
                 else "onnx_export_results/M2_FP32_800.onnx")
    folder = Path("datasets_real_world/defectdet/training_100/development_only/images") if args.r2 else DEFAULT_VAL_DIR
    with tempfile.TemporaryDirectory(prefix="pcb-browser-") as directory:
        root = Path(directory)
        page = DASHBOARD_HTML
        if args.interactions:
            image = sorted(folder.glob("*.png" if args.r2 else "*.jpg"))[0].read_bytes()
            script = INTERACTIONS.replace("BASE64_IMAGE", base64.b64encode(image).decode("ascii"))
            page = page.replace("</body>", script + "</body>")
        with patch("pcb_dashboard.DASHBOARD_HTML", page), create_server(port=0, model_path=model, replay_dir=folder, db_path=root / "history.sqlite") as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                if args.serve_test:
                    print(server.server_port, flush=True)
                    threading.Event().wait(100)
                    return
                result = subprocess.run(
                    [
                        str(args.browser), "--headless=new", "--disable-gpu", "--disable-background-networking",
                        "--no-first-run", "--no-default-browser-check", f"--user-data-dir={root / 'profile'}",
                        "--virtual-time-budget=12000", "--dump-dom", f"http://127.0.0.1:{server.server_port}/",
                    ],
                    capture_output=True, timeout=35, check=True,
                )
                dom = result.stdout.decode("utf-8", errors="replace")
                assert model.name in dom.split('id="sysMeta">', 1)[1].split("</div>", 1)[0]
                if args.interactions:
                    assert '<body data-pcb-browser-check="pass">' in dom, (
                        dom.split('id="operationStatus"', 1)[1].split("</p>", 1)[0]
                    )
                    print("PASS: Edge exercised preview, ROI, upload, annotated image, zoom, replay, analytics, history filtering and CSV.")
                else:
                    assert "0 inspections" in dom.split('id="analytics">', 1)[1].split("</div>", 1)[0]
                    assert "0 results" in dom.split('id="pageInfo">', 1)[1].split("</span>", 1)[0]
                    print("PASS: Edge rendered model health, stored analytics and empty history.")
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()

"""Model-free geometry, quality, storage and request tests."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from pcb_camera import CameraConfig, CameraUnavailable, inspect_camera
from pcb_dashboard import BoundedServer, DashboardContext, make_handler, parse_upload
from pcb_inference_engine import decode_predictions, letterbox
from pcb_quality import QualityGateConfig, QualityRuleThresholds
from pcb_storage import InspectionStore, StorageFullError, sanitize_csv_cell


class GeometryTests(unittest.TestCase):
    def test_letterbox_and_inverse(self):
        for width, height in [(640, 640), (640, 480), (480, 640), (639, 479), (511, 613)]:
            with self.subTest(width=width, height=height):
                image = np.full((height, width, 3), (10, 20, 30), dtype=np.uint8)
                tensor, gain, left, top = letterbox(image, 800)
                self.assertEqual(tensor.shape, (1, 3, 800, 800))
                np.testing.assert_allclose(tensor[0, :, 400, 400], np.array([30, 20, 10]) / 255)
                sx, sy = gain
                self.assertEqual(left, (800 - round(width * sx)) // 2)
                self.assertEqual(top, (800 - round(height * sy)) // 2)
                box = np.array([-2, 5, width + 2, height - 5], dtype=np.float32)
                x1, y1, x2, y2 = box * [sx, sy, sx, sy] + [left, top, left, top]
                pred = np.zeros((1, 10, 1), dtype=np.float32)
                pred[0, :5, 0] = [(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1, 0.8]
                detections = decode_predictions(pred, image.shape, gain, left, top, 0.25, 0.7, 300)
                np.testing.assert_allclose(detections[0], [0, 5, width, height-5, 0.8, 0], atol=0.0001)

    def test_quality_configuration(self):
        for kwargs in ({"max_noise_proxy": float("nan")}, {"max_pct_dark": 101},
                       {"min_gray_mean": 10, "max_gray_mean": 5}, {"max_noise_proxy": True}):
            with self.assertRaises(ValueError):
                QualityRuleThresholds(**kwargs)
        self.assertEqual(QualityRuleThresholds(max_noise_proxy=0).max_noise_proxy, 0)
        with self.assertRaises(ValueError):
            QualityGateConfig("invalid", "test", "1", QualityRuleThresholds(), {})


class StorageAndHTTPTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = InspectionStore(self.root / "history.sqlite")
        self.context = DashboardContext(SimpleNamespace(), self.store, self.root / "missing")
        self.server = self.start_server(self.context)

    def start_server(self, context):
        server = BoundedServer(("127.0.0.1", 0), make_handler(context))
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def request(self, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            connection.request("GET" if body is None else "POST", path, body, headers or {})
            reply = connection.getresponse()
            return reply.status, reply.read()
        finally:
            connection.close()

    def test_replay_validation_and_busy(self):
        self.assertEqual(self.request("/api/replay", b"{}")[0], 404)
        self.context.replay_manifest = [self.root / "frame.png"]
        for invalid in (b"[]", b"{", b'{"count":true}', b'{"start_index":-1}', b'{"count":21}'):
            self.assertEqual(self.request("/api/replay", invalid)[0], 400)
        with self.context.operation:
            self.assertEqual(self.request("/api/replay", b"{}")[0], 409)
            self.assertEqual(self.request("/api/inspect", b"image")[0], 409)
        self.assertEqual(self.request("/api/camera", b"{}")[0], 503)

    def test_camera_stream_api(self):
        import time
        self.assertEqual(self.request("/api/camera/start", b"{}")[0], 503)
        self.context.camera_config = CameraConfig()
        self.context.depth = 1
        self.context.service.inspect_image = Mock(return_value=(
            {"state":"NO_DEFECT_DETECTED", "timings_ms":{"total_ms":1}}, None))
        def read():
            time.sleep(.01)
            return True, np.zeros((16,16,3),np.uint8)
        with patch("pcb_camera.cv2.VideoCapture") as factory:
            factory.return_value.read.side_effect = read
            self.assertEqual(self.request("/api/camera/start", b"{}")[0], 200)
            try:
                self.assertEqual(self.request("/api/replay", b"{}")[0], 409)
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    data = json.loads(self.request("/api/camera/status")[1])
                    if data["session"]["completed"]:
                        break
                    time.sleep(.01)
            finally:
                reply = json.loads(self.request("/api/camera/stop", b"{}")[1])
            self.assertGreater(reply["completed"], 0)
            self.assertEqual(reply["pending"], 0)
            factory.return_value.release.assert_called_once()

    def test_no_live_model_switch(self):
        with self.context.operation:
            self.assertEqual(self.request("/api/model", b'{"profile":"R2"}')[0], 404)
        self.assertEqual(self.request("/api/model", b'{"profile":"R2"}')[0], 404)

    def test_upload_validation(self):
        content_type = "multipart/form-data; boundary=pcb"
        part = b'--pcb\r\nContent-Disposition: form-data; name="image"; filename="x.png"\r\n\r\ninvalid\r\n'
        for body in (part, part * 2 + b"--pcb--\r\n", part + b"--pcb--\r\n"):
            self.assertEqual(self.request("/api/inspect", body, {"Content-Type": content_type})[0], 400)
        self.assertEqual(parse_upload(content_type, part + b"--pcb--\r\n")["image"][1], b"invalid")
        self.assertEqual(self.request("/api/inspect", b"x", {"Content-Length": "16777217"})[0], 413)
        self.assertEqual(self.request("/api/history", headers={"Host": "external.invalid"})[0], 403)

    def test_upload_dimensions_checked_before_decode(self):
        image = BytesIO()
        Image.new("RGB", (9000, 3)).save(image, format="PNG")
        body = (b'--pcb\r\nContent-Disposition: form-data; name="image"; filename="x.png"\r\n\r\n'
                + image.getvalue() + b'\r\n--pcb--\r\n')
        self.assertEqual(self.request("/api/inspect", body, {"Content-Type": "multipart/form-data; boundary=pcb"})[0], 413)

    def test_concurrent_upload_and_replay(self):
        active = threading.Event()
        release = threading.Event()

        def inspect(*args, **kwargs):
            active.set()
            if not release.wait(timeout=3):
                raise RuntimeError("Test did not release the active replay.")
            result = {"source": "dataset_replay", "state": "NO_DEFECT_DETECTED",
                      "timings_ms": {"total_ms": 1}}
            return result, None, None

        self.context.replay_manifest = [self.root / "frame.png"]
        self.context.service.inspect_file = inspect
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(self.request, "/api/replay", b"{}")
            try:
                self.assertTrue(active.wait(timeout=3))
                self.assertEqual(self.request("/api/inspect", b"image")[0], 409)
                self.assertEqual(self.request("/api/replay", b"{}")[0], 409)
            finally:
                release.set()
            self.assertEqual(pending.result(timeout=3)[0], 200)
        self.assertEqual(self.store.list_history()["total"], 1)

    def test_request_body_deadline(self):
        with patch("pcb_dashboard.REQUEST_TIMEOUT_SECONDS", 0.2):
            self.assertEqual(self.request("/api/inspect", b"a", {"Content-Length": "2"})[0], 408)

    def test_replay_reports_and_persists_inference_error(self):
        self.context.replay_manifest = [self.root / "frame.png"]
        result = {"source": "dataset_replay", "state": "ERROR", "error": "Injected inference failure",
                  "timings_ms": {"total_ms": 1}}
        self.context.service.inspect_file = Mock(return_value=(result, None, None))
        status, body = self.request("/api/replay", b'{"count":2}')
        self.assertEqual(status, 422)
        reply = json.loads(body)
        self.assertEqual(reply["processed"], 1)
        self.assertEqual(self.store.get_inspection(reply["last_inspection"]["id"])["error"], result["error"])

    def test_history_restart_export_and_artifacts(self):
        image = np.zeros((9, 8, 3), dtype=np.uint8)
        det = dict(class_id=0, class_name="open", score=0.8, x1=1, y1=1, x2=4, y2=4, band="high")
        result = {"source": "upload", "source_name": " =test", "state": "DEFECT_FLAGGED",
                  "detections": [det], "timings_ms": {"total_ms": 23}}
        record = self.store.save_inspection(result, image, image)
        self.server.shutdown()
        self.server.server_close()
        reopened = InspectionStore(self.store.db_path)
        self.server = self.start_server(DashboardContext(self.context.service, reopened, self.root / "missing"))
        self.assertEqual(reopened.get_inspection(record)["detections"][0]["score"], 0.8)
        code, body = self.request("/api/history?search=test&state=DEFECT_FLAGGED&source=upload&defect=open")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["total"], 1)
        self.assertEqual(json.loads(self.request("/api/history?offset=1")[1])["items"], [])
        self.assertEqual(self.request("/api/history?offset=9223372036854775808")[0], 400)
        self.assertEqual(self.request(f"/api/inspection/{record}/image/original")[0], 200)
        self.assertIn(b"' =test", self.request("/api/export")[1])
        self.assertEqual(sanitize_csv_cell("@formula"), "'@formula")
        self.assertEqual(reopened.analytics()["bands"], {"high": 1})
        self.assertEqual(reopened.checkpoint()[0], 0)

    def test_failed_transaction_cleans_artifacts_and_budget_keeps_history(self):
        image = np.zeros((9, 8, 3), dtype=np.uint8)
        with self.assertRaises(KeyError):
            self.store.save_inspection({"detections": [{}]}, image, image)
        self.assertEqual(list(self.store.orig_dir.iterdir()), [])
        self.assertEqual(list(self.store.ann_dir.iterdir()), [])
        self.assertEqual(self.store.list_history()["total"], 0)
        limited = InspectionStore(self.store.db_path, max_bytes=1)
        with self.assertRaises(StorageFullError):
            limited.save_inspection({})
        self.assertTrue(limited.storage_status()["warning"])


class CameraTests(unittest.TestCase):
    def test_mock_camera_releases_device(self):
        device = Mock()
        device.read.return_value = True, np.zeros((10, 10, 3), dtype=np.uint8)
        service = Mock()
        service.inspect_image.return_value = ({"timings_ms": {}}, None)
        result, _, _, _ = inspect_camera(service, CameraConfig(), lambda index: device)
        self.assertGreaterEqual(result["timings_ms"]["capture_ms"], 0)
        self.assertEqual(service.inspect_image.call_args.kwargs["source"], "physical_camera")
        device.release.assert_called_once()
        device.reset_mock()
        device.isOpened.return_value = False
        with self.assertRaises(CameraUnavailable):
            inspect_camera(service, CameraConfig(), lambda index: device)
        device.release.assert_called_once()

"""Comprehensive integration and unit tests for the PCB inspection software prototype."""

from __future__ import annotations

import http.client
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pcb_batch_replay import build_deterministic_manifest, run_batch
from pcb_dashboard import create_server
from pcb_inference_engine import PCBInferenceEngine
from pcb_inspection import (
    DEFAULT_MODEL_PATH,
    PCBInspectionService,
    STATE_DEFECT_FLAGGED,
    STATE_ERROR,
    STATE_NO_DEFECT,
    STATE_REACQUIRE,
    STATE_REVIEW_REQUIRED,
    categorize_detections,
    determine_inspection_state,
)
from pcb_quality import (
    QualityGateConfig,
    QualityRuleThresholds,
    assess_image_quality,
    compute_quality_metrics,
)
from pcb_roi import ROISpec
from pcb_storage import sanitize_csv_cell


VAL_DIR = BASE_DIR / "pcb_group_disjoint_yolo" / "images" / "val"
SAMPLE_IMAGE = sorted(VAL_DIR.glob("*.jpg"))[0]
QUALITY_CONFIG_PATH = BASE_DIR / "quality_gate_results" / "quality_gate_config.json"


def encode_multipart_form(field_name: str, filename: str, data: bytes) -> tuple[str, bytes]:
    boundary = "----PCBTestBoundary7MA4YWxkTrZu0gW"
    lines = [
        f"--{boundary}".encode(),
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"'.encode(),
        b"Content-Type: image/jpeg",
        b"",
        data,
        f"--{boundary}--".encode(),
        b"",
    ]
    body = b"\r\n".join(lines)
    return f"multipart/form-data; boundary={boundary}", body


class TestQualityAndGate(unittest.TestCase):
    def test_extreme_frames_and_invalid_inputs(self) -> None:
        black = np.zeros((128, 128, 3), dtype=np.uint8)
        white = np.full((128, 128, 3), 255, dtype=np.uint8)
        rng = np.random.default_rng(7)
        noisy = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)

        m_black, _ = compute_quality_metrics(black)
        self.assertEqual(m_black["gray_mean"], 0.0)
        self.assertEqual(m_black["pct_dark"], 100.0)

        m_white, _ = compute_quality_metrics(white)
        self.assertEqual(m_white["gray_mean"], 255.0)
        self.assertEqual(m_white["pct_bright"], 100.0)

        m_noisy, _ = compute_quality_metrics(noisy)
        self.assertGreater(m_noisy["noise_proxy"], 10.0)

        for bad in (None, np.zeros((10, 10), dtype=np.uint8), np.zeros((10, 10, 3), dtype=np.float32), np.zeros((2, 2, 3), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                compute_quality_metrics(bad)  # type: ignore[arg-type]

    def test_gate_modes_and_provenance(self) -> None:
        cfg = QualityGateConfig.from_json(QUALITY_CONFIG_PATH)
        self.assertEqual(cfg.status, "synthetic_provisional")
        self.assertEqual(cfg.mode, "advisory")

        black = np.zeros((128, 128, 3), dtype=np.uint8)
        adv = assess_image_quality(black, cfg)
        self.assertEqual(adv["gate_status"], "ADVISORY_WARNING")
        self.assertFalse(adv["rejected"])
        self.assertTrue(len(adv["reasons"]) > 0)

        enforced = QualityGateConfig(
            mode="enforce",
            status="synthetic_provisional",
            version="1.0",
            thresholds=QualityRuleThresholds(min_gray_mean=10.0),
            provenance={},
        )
        rej = assess_image_quality(black, enforced)
        self.assertEqual(rej["gate_status"], "REJECTED")
        self.assertTrue(rej["rejected"])


class TestConfidenceAndStatePolicy(unittest.TestCase):
    def test_threshold_boundaries(self) -> None:
        raw = np.array(
            [
                [10, 10, 20, 20, 0.25, 0],   # excluded (strict > 0.25)
                [10, 10, 20, 20, 0.251, 0],  # review
                [10, 10, 20, 20, 0.55, 1],   # review (<= 0.55)
                [10, 10, 20, 20, 0.551, 1],  # high (> 0.55)
            ],
            dtype=np.float64,
        )
        dets, counts = categorize_detections(raw)
        self.assertEqual(len(dets), 3)
        self.assertEqual([d["band"] for d in dets], ["review", "review", "high"])
        self.assertEqual(counts["open"]["review"], 1)
        self.assertEqual(counts["short"]["review"], 1)
        self.assertEqual(counts["short"]["high"], 1)

    def test_state_precedence(self) -> None:
        high_det = [{"band": "high"}]
        rev_det = [{"band": "review"}]
        q_ok = {"rejected": False, "reasons": []}
        q_warn = {"rejected": False, "reasons": ["low_sharpness"]}
        q_rej = {"rejected": True, "reasons": ["low_sharpness"]}

        self.assertEqual(determine_inspection_state(high_det, q_ok, error="boom"), STATE_ERROR)
        self.assertEqual(determine_inspection_state(high_det, q_rej), STATE_REACQUIRE)
        self.assertEqual(determine_inspection_state(high_det + rev_det, q_warn), STATE_DEFECT_FLAGGED)
        self.assertEqual(determine_inspection_state(rev_det, q_ok), STATE_REVIEW_REQUIRED)
        self.assertEqual(determine_inspection_state([], q_warn), STATE_REVIEW_REQUIRED)
        self.assertEqual(determine_inspection_state([], q_ok), STATE_NO_DEFECT)


class TestInspectionServiceAndDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.service = PCBInspectionService(model_path=DEFAULT_MODEL_PATH, threads=4)
        cls.engine = PCBInferenceEngine(DEFAULT_MODEL_PATH, threads=4, confidence=0.25, iou_threshold=0.70, max_det=300)

    def test_engine_equivalence_and_roi(self) -> None:
        img = cv2.imread(str(SAMPLE_IMAGE))
        assert img is not None
        eng_det, _ = self.engine.predict(img)
        res_full, ann = self.service.inspect_image(img, source="test", source_name=SAMPLE_IMAGE.name)
        self.assertIsNotNone(ann)
        self.assertEqual(len(res_full["detections"]), len(eng_det))
        for d, row in zip(res_full["detections"], eng_det):
            self.assertAlmostEqual(d["x1"], float(row[0]), places=4)
            self.assertAlmostEqual(d["score"], float(row[4]), places=5)

        # Paste onto canvas with offset ROI and verify restored coords match
        canvas = np.full((800, 900, 3), 120, dtype=np.uint8)
        ox, oy = 113, 77
        h, w = img.shape[:2]
        canvas[oy : oy + h, ox : ox + w] = img
        res_roi, _ = self.service.inspect_image(
            canvas,
            roi_spec=ROISpec(x=ox, y=oy, width=w, height=h),
            render_annotated=False,
        )
        self.assertEqual(len(res_roi["detections"]), len(eng_det))
        if len(eng_det) > 0:
            self.assertAlmostEqual(res_roi["detections"][0]["x1"], float(eng_det[0, 0]) + ox, places=4)
            self.assertAlmostEqual(res_roi["detections"][0]["y1"], float(eng_det[0, 1]) + oy, places=4)

    def test_missing_model_actionable_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            PCBInspectionService(model_path=BASE_DIR / "does_not_exist.onnx")

    def test_runtime_dependency_isolation(self) -> None:
        code = (
            "import sys; "
            "import pcb_inspection, pcb_quality, pcb_roi, pcb_storage, pcb_dashboard, pcb_batch_replay; "
            "assert 'torch' not in sys.modules, 'torch leaked'; "
            "assert 'ultralytics' not in sys.modules, 'ultralytics leaked'; "
            "print('ISOLATION_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ISOLATION_OK", proc.stdout)

    def test_dashboard_end_to_end_and_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "test.sqlite3"
            server = create_server(host="127.0.0.1", port=0, db_path=db_path)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)

                conn.request("GET", "/")
                r_home = conn.getresponse()
                self.assertEqual(r_home.status, 200)
                r_home.read()

                conn.request("GET", "/api/health")
                r_health = conn.getresponse()
                self.assertEqual(r_health.status, 200)
                health = json.loads(r_health.read().decode("utf-8"))
                self.assertEqual(health["resolution"], 800)

                # Valid upload
                ctype, body = encode_multipart_form("image", SAMPLE_IMAGE.name, SAMPLE_IMAGE.read_bytes())
                conn.request("POST", "/api/inspect", body=body, headers={"Content-Type": ctype, "Content-Length": str(len(body))})
                r_insp = conn.getresponse()
                self.assertEqual(r_insp.status, 200)
                insp = json.loads(r_insp.read().decode("utf-8"))
                insp_id = insp["id"]
                self.assertIn(insp["state"], {STATE_DEFECT_FLAGGED, STATE_REVIEW_REQUIRED, STATE_NO_DEFECT})
                self.assertTrue(insp["has_annotated"])

                conn.request("GET", f"/api/inspection/{insp_id}/image/annotated")
                r_img = conn.getresponse()
                self.assertEqual(r_img.status, 200)
                self.assertTrue(r_img.read().startswith(b"\x89PNG"))

                # Invalid image upload
                ctype_bad, body_bad = encode_multipart_form("image", "bad.jpg", b"not-an-image")
                conn.request("POST", "/api/inspect", body=body_bad, headers={"Content-Type": ctype_bad, "Content-Length": str(len(body_bad))})
                r_bad = conn.getresponse()
                self.assertEqual(r_bad.status, 400)
                r_bad.read()

                # Oversized Content-Length
                conn.request("POST", "/api/inspect", body=b"", headers={"Content-Length": str(32 * 1024 * 1024)})
                r_big = conn.getresponse()
                self.assertEqual(r_big.status, 413)
                r_big.read()

                # Replay endpoint
                rep_body = json.dumps({"start_index": 0, "count": 2}).encode("utf-8")
                conn.request("POST", "/api/replay", body=rep_body, headers={"Content-Type": "application/json", "Content-Length": str(len(rep_body))})
                r_rep = conn.getresponse()
                self.assertEqual(r_rep.status, 200)
                rep_data = json.loads(r_rep.read().decode("utf-8"))
                self.assertEqual(rep_data["processed"], 2)

                # History & CSV export
                conn.request("GET", "/api/history?limit=10&offset=0")
                r_hist = conn.getresponse()
                self.assertEqual(r_hist.status, 200)
                hist = json.loads(r_hist.read().decode("utf-8"))
                self.assertEqual(hist["total"], 3)

                conn.request("GET", "/api/export")
                r_exp = conn.getresponse()
                self.assertEqual(r_exp.status, 200)
                csv_text = r_exp.read().decode("utf-8")
                self.assertIn(SAMPLE_IMAGE.name, csv_text)
                conn.close()
            finally:
                server.shutdown()
                server.server_close()

            # CSV formula injection guard
            self.assertEqual(sanitize_csv_cell("=CMD()"), "'=CMD()")

            # Batch CLI helper with 1 valid + 1 corrupt file
            batch_in = tmp_path / "batch_in"
            batch_in.mkdir()
            (batch_in / SAMPLE_IMAGE.name).write_bytes(SAMPLE_IMAGE.read_bytes())
            (batch_in / "corrupt.jpg").write_bytes(b"corrupt")
            batch_res = run_batch(
                service=self.service,
                input_dir=batch_in,
                output_csv=tmp_path / "batch_out.csv",
            )
            self.assertEqual(batch_res["processed_files"], 2)
            self.assertEqual(batch_res["counts_by_state"].get(STATE_ERROR), 1)
            self.assertEqual(len(build_deterministic_manifest(VAL_DIR, limit=10, seed=42)), 10)


if __name__ == "__main__":
    unittest.main()

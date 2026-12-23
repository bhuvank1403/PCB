import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pcb_inference_engine import PCBInferenceEngine, decode_predictions, NAMES
from pcb_inspection import PCBInspectionService
from pcb_storage import InspectionStore
from verify_r2_runtime import model


class Profiles(unittest.TestCase):
    def test_decode(self):
        for n in (9, 10):
            a = np.zeros((1, n, 4), np.float32)
            a[0, :4] = 10
            a[0, 4] = [.9, .8, 0, .25]
            a[0, -1, 2] = .7
            out = decode_predictions(a, (20, 20), (1, 1), 0, 0)
            self.assertEqual(list(out[:, 5]), [0, n-5])

    def test_contract(self):
        with self.assertRaises(ValueError):
            PCBInferenceEngine(model, profile="M2")
        with patch("pcb_inference_engine.ort.InferenceSession") as session:
            for names in ({}, NAMES["M2"], dict(NAMES["R2"], **{"0": "spur"}),
                          {**NAMES["R2"], 0: "spur", 2: "open_circuit"}):
                session.return_value.get_modelmeta.return_value.custom_metadata_map = {"names": repr(names)}
                with self.assertRaises(ValueError):
                    PCBInferenceEngine(model)

    def test_mixed_history(self):
        image = np.zeros((301, 517, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.sqlite"
            for p, label in [(None, "mousebite"), (model, "spur")]:
                svc = PCBInspectionService(p)
                store = InspectionStore(path)
                fake = np.array([[1, 2, 5, 7, .99, 2]])
                timings = dict(preprocess_ms=1, inference_ms=1, postprocess_ms=1)
                with patch.object(svc.engine, "predict", return_value=(fake, timings)):
                    result, ann = svc.inspect_image(image)
                self.assertEqual(result["detections"][0]["class_name"], label)
                key = store.save_inspection(result, image, ann)
                self.assertEqual(store.analytics(svc.model_hash)["classes"], {label: 1})
                self.assertIn(svc.model_hash, store.export_csv())
                if p is None:
                    old = store.get_inspection(key)
            self.assertEqual(store.get_inspection(old["id"]), old)
            self.assertEqual(result["state"], "REVIEW_REQUIRED")
            self.assertIsNone(result["high_threshold"])
            with patch.object(svc.engine, "predict", side_effect=RuntimeError):
                result, ann = svc.inspect_image(image, quality_config=replace(svc.quality_config, mode="enforce"))
                self.assertEqual(result["state"], "ERROR")
                self.assertEqual(result["quality"]["gate_mode"], "advisory")
                self.assertIsNone(ann)

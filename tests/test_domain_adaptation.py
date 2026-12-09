import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from domain_adaptation.download import extract
from domain_adaptation.evaluate import replay
from domain_adaptation.metrics import average_precision, evaluate, match
from domain_adaptation.prepare import coco_index, fingerprint, xyxy
from domain_adaptation.preprocess import VARIANTS, preprocess, tile_origins


class TestPreprocessing(unittest.TestCase):
    def test_geometry_dtype_and_immutability(self):
        image = np.random.default_rng(1).integers(0, 256, (51, 67, 3), dtype=np.uint8)
        original = image.copy()
        for variant in VARIANTS:
            result = preprocess(image, variant)
            self.assertEqual(result.shape, original.shape)
            self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(image, original)

    def test_binary_polarities_complement(self):
        image = np.random.default_rng(1).integers(0, 256, (51, 67, 3), dtype=np.uint8)
        for positive, inverse in (("C4", "C4_inv"), ("C5", "C5_inv"), ("C6", "C6_inv"),
                                  ("C7_candidate", "C7_inverse")):
            np.testing.assert_array_equal(preprocess(image, positive), 255 - preprocess(image, inverse))

    def test_tile_coverage(self):
        for length in (50, 800, 801, 2639):
            covered = np.zeros(length, dtype=bool)
            for x in tile_origins(length):
                covered[x:x + 800] = True
            self.assertTrue(covered.all())

    def test_tile_coordinates_and_cross_tile_nms(self):
        class Engine:
            def predict(self, image):
                x = 300 - int(image[0, 0, 0]) * 2
                return np.array([[x, 40, x + 10, 50, 0.8, 0]], dtype=np.float32), {
                    "inference_ms": 1, "preprocess_ms": 1}
        image = np.zeros((600, 900, 3), dtype=np.uint8)
        image[:, 100:] = 50
        boxes, timing = replay(Engine(), image, "C8")
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["bbox"], [300, 40, 310, 50])
        self.assertEqual(timing["tiles"], 2)


class TestAnnotations(unittest.TestCase):
    def test_conversions(self):
        self.assertEqual(xyxy([4, 3, 5, 2], "coco", 10, 10), [4, 3, 9, 5])
        self.assertEqual(xyxy([0.5, 0.5, 0.5, 0.5], "yolo", 20, 40), [5, 10, 15, 30])
        self.assertEqual(xyxy([1, 2, 4, 1, 5, 4, 2, 5], "polygon", 10, 10), [1, 1, 5, 5])

    def test_boundary_roundoff_and_invalid_boxes(self):
        self.assertEqual(xyxy([0.4999998, 0.5, 1, 1], "yolo", 640, 640)[0], 0)
        for box in ([-1, 2, 4, 4], [3, 3, 0, 4], [float("nan"), 1, 4, 4], [1, 1, 20, 4]):
            with self.assertRaises(ValueError):
                xyxy(box, "coco", 10, 10)

    def test_coco_rejects_orphan_annotation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "annotations.json"
            path.write_text(json.dumps({"categories": [], "images": [],
                                        "annotations": [{"id": 7, "image_id": 22}]}))
            with self.assertRaisesRegex(ValueError, "Orphan"):
                coco_index(path)

    def test_dhash_stable_for_identical_content(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        self.assertEqual(fingerprint(image), fingerprint(image.copy()))

    def test_archive_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "test.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("../out.txt", "unsafe")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                extract(archive, root / "data")
            self.assertFalse((root / "data").exists())


class TestMetrics(unittest.TestCase):
    def test_matching_prioritizes_score_and_only_matches_once(self):
        b = {"bbox": [0, 0, 10, 10]}
        rows, missed = match([b], [dict(b, score=0.1), dict(b, score=0.9)], 0.5)
        self.assertEqual(rows, [(1, "tp"), (0, "fp")])
        self.assertFalse(missed)

    def test_ap_with_false_positive_ranked_first(self):
        self.assertEqual(average_precision([(0.2, "tp"), (0.9, "fp")], 1), 0.5)
        self.assertIsNone(average_precision([], 0))
        self.assertEqual(average_precision([], 1), 0)

    def test_scope_and_ignored_regions_and_negatives(self):
        gt = {"bbox": [0, 0, 10, 10], "class_id": 0}
        extra = {"bbox": [20, 20, 40, 40], "class_id": None}
        predictions = [dict(gt, score=0.8), dict(extra, class_id=0, score=0.9),
                       dict(gt, class_id=5, score=0.99)]
        result, failures = evaluate([
            dict(id="a", status="annotated", boxes=[gt, extra], predictions=predictions),
            dict(id="b", status="verified_negative", boxes=[], predictions=[dict(gt, score=0.9)]),
        ], [0])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        self.assertEqual(result["negative_false_alarms_per_image"], 1)
        self.assertEqual(result["map50"], 0.5)
        self.assertEqual(len(failures), 1)


if __name__ == "__main__":
    unittest.main()

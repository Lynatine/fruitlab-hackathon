import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from fruitlab.core import Box
from fruitlab.dataset import write_labels
from fruitlab.release_batch import run_batch


class FixturePipeline:
    def predict_ranked(self, photo):
        red, _, blue = photo.getpixel((0, 0))
        working, ranked = [], []
        if red > 128:
            working = [Box(0, (2, 4, 12, 14), 0.9)]
            ranked = list(working)
        if blue > 128:
            ranked = [Box(3, (5, 5, 15, 15), 0.2)]
        return working, {"confidence": 0.35}, 7, ranked


class ReleaseBatchTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.images, self.labels, self.output = (root / name for name in ("images", "labels", "run"))
        (self.images / "nested").mkdir(parents=True)
        for name, color in (("apple.jpg", "red"), ("nested/low.png", "blue"), ("zero.png", "black")):
            Image.new("RGB", (20, 20), color).save(self.images / name)

    def read(self, name):
        return json.loads((self.output / name).read_bytes())

    def test_unlabeled_exports_include_photos_without_working_boxes(self):
        report = run_batch(self.images, self.output, FixturePipeline(), config_sha256="fixture")
        self.assertNotIn("metrics", report)
        self.assertEqual(report["release_config_sha256"], "fixture")
        self.assertEqual(report["timing"]["inference_median_ms"], 7)
        rows = self.read("predictions.json")
        self.assertEqual([(row["image_id"], row["file_name"], row["total"]) for row in rows],
                         [(1, "apple.jpg", 1), (2, "nested/low.png", 0), (3, "zero.png", 0)])
        self.assertEqual([row["id"] for row in self.read("images.coco.json")["images"]], [1, 2, 3])
        self.assertEqual([row["image_id"] for row in self.read("predictions.coco.json")], [1])
        self.assertEqual([row["image_id"] for row in self.read("ranked.coco.json")], [1, 2])
        with self.assertRaisesRegex(ValueError, "уже есть"):
            run_batch(self.images, self.output, FixturePipeline())

    def test_labeled_metrics_distinguish_operating_counts_from_ranked_ap(self):
        for name, boxes in (("apple.txt", [Box(0, (2, 4, 12, 14))]),
                            ("nested/low.txt", [Box(3, (5, 5, 15, 15))]), ("zero.txt", [])):
            write_labels(self.labels / name, boxes, 20, 20)
        report = run_batch(self.images, self.output, FixturePipeline(), labels=self.labels)
        metrics = report["metrics"]
        working = metrics["working_point"]
        self.assertEqual(working["per_class"]["apple"]["f1"], 1.0)
        self.assertEqual(working["per_class"]["orange"]["fn"], 1)
        self.assertAlmostEqual(working["count_mae"], 1 / 3)
        self.assertAlmostEqual(working["count_mae_per_image_and_class"], 1 / 12)
        self.assertAlmostEqual(metrics["ap_working_predictions"]["map50"], 0.5)
        self.assertAlmostEqual(metrics["ap_raw_detector_ranked_before_nms_and_verifiers"]["map50"], 1.0)
        self.assertEqual(self.read("predictions.json")[2]["truth_total"], 0)

    def test_missing_label_cannot_silently_count_as_background(self):
        with self.assertRaisesRegex(ValueError, "Нет разметки"):
            run_batch(self.images, self.output, FixturePipeline(), labels=self.labels)
        self.assertFalse((self.output / "run.json").exists())

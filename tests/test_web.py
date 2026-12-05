import csv
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from fruitlab.core import Box
from fruitlab.web import create_app


class StubPipeline:
    def predict(self, photo):
        boxes = [] if photo.getpixel((0, 0))[0] == 0 else [Box(0, (1, 2, 10, 12), 0.9)]
        return boxes, {"name": "Test pipeline"}, 1


class WebTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "fruitlab.sqlite3"
        self.client = self.open_app()

    def open_app(self):
        return create_app(".", self.database, pipeline=StubPipeline()).test_client()

    def submit(self, color, name="фото.png"):
        image = BytesIO()
        Image.new("RGB", (20, 20), color).save(image, format="PNG")
        image.seek(0)
        return self.client.post("/api/analyses", data={"image": (image, name)})

    def test_saves_one_record_and_image_across_restarts(self):
        response = self.submit("red")
        self.assertEqual(response.status_code, 201)
        result = response.get_json()
        self.assertEqual(result["counts"], dict(apple=1, banana=0, pear=0, orange=0))
        self.assertEqual(self.client.get("/api/history").get_json(), [])
        record_id = result["id"]
        self.assertEqual(self.client.get(f"/api/export/json/{record_id}").status_code, 404)
        saved = self.client.post(f"/api/analyses/{record_id}/save").get_json()
        self.assertIsNotNone(saved["saved_at"])
        self.assertEqual(self.client.post(f"/api/analyses/{record_id}/save").get_json(), saved)

        reopened = self.open_app()
        self.assertEqual(len(reopened.get("/api/history").get_json()), 1)
        self.assertEqual(reopened.get(f"/api/history/{record_id}").get_json(), saved)
        self.assertEqual(reopened.get(f"/api/export/json/{record_id}").get_json(), saved)
        image = reopened.get(result["image_url"])
        self.assertEqual(image.mimetype, "image/jpeg")
        self.assertEqual(Image.open(BytesIO(image.data)).size, (20, 20))

    def test_csv_includes_empty_detection_and_class_rows(self):
        for color, name in (("red", "=photo.png"), ("black", "фон.png")):
            result = self.submit(color, name).get_json()
            self.client.post(f"/api/analyses/{result['id']}/save")

        response = self.client.get("/api/export/csv")
        self.assertIn("attachment", response.headers["Content-Disposition"])
        rows = list(csv.DictReader(StringIO(response.data.decode("utf-8-sig"))))
        self.assertEqual([(r["file_name"], r["total"], r["class"]) for r in rows],
                         [("фон.png", "0", ""), ("'=photo.png", "1", "apple")])

    def test_rejects_missing_or_invalid_image(self):
        self.assertEqual(self.client.post("/api/analyses").status_code, 400)
        payload = {"image": (BytesIO(b"definitely not an image"), "incorrect.png")}
        self.assertEqual(self.client.post("/api/analyses", data=payload).status_code, 400)
        self.assertEqual(self.client.get("/api/history").get_json(), [])


if __name__ == "__main__":
    unittest.main()

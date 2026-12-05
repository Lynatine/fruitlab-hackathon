"""Local web interface for the evaluated RF-DETR v6 and CLIP pipeline."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timedelta, timezone
from functools import cached_property
from io import BytesIO, StringIO
import json
from pathlib import Path
import sqlite3
from threading import Lock
from time import perf_counter
from uuid import uuid4

from flask import Flask, abort, jsonify, render_template, request, send_file

from .core import MAX_UPLOAD, NAMES, RUSSIAN, counts, decode_image, encode_image, sha256
from .exposure import correct_if_dark


class FruitPipeline:
    def __init__(self, weights, config=None):
        self.weights = weights
        self.config = config or {}
        self.lock = Lock()

    @cached_property
    def dark_exposure(self):
        values = self.config.get("dark_exposure")
        if values is None:
            return None
        if not isinstance(values, dict) or set(values) != {"median_max", "p90_max", "gamma"}:
            raise ValueError("У коррекции света нужны median_max, p90_max и gamma.")
        values = {key: float(value) for key, value in values.items()}
        if not 0 <= values["median_max"] <= values["p90_max"] <= 1 or not 0 < values["gamma"] <= 1:
            raise ValueError("Настройки коррекции света выходят за допустимые пределы.")
        return values

    @cached_property
    def banana_detector(self):
        file_name = self.config.get("banana_detector_file")
        if not file_name:
            return None
        from benchmarks.audit_fruit_v6 import FruitV6

        checkpoint = self.weights / file_name
        if sha256(checkpoint) != self.config.get("banana_detector_sha256"):
            raise ValueError("Контрольная сумма детектора бананов не совпадает с конфигурацией.")
        _, primary, _, _ = self.models
        return FruitV6(self.weights, checkpoint, hands=primary.hands)

    @cached_property
    def models(self):
        import torch
        from benchmarks.audit_fruit_v6 import CONFIDENCE, NMS_IOU, WEIGHTS, FruitV6
        from benchmarks.orange_clip_verifier import MARGIN, OrangeCLIPVerifier

        torch.set_num_threads(min(4, torch.get_num_threads()))
        override = self.config.get("detector_file")
        checkpoint = self.weights / override if override else None
        expected = self.config.get("detector_sha256", WEIGHTS["rf-detr-nano-clean.pth"])
        if sha256(checkpoint or self.weights / "rf-detr-nano-clean.pth") != expected:
            raise ValueError("Контрольная сумма детектора не совпадает с конфигурацией.")
        detector = FruitV6(self.weights, checkpoint)
        clip = OrangeCLIPVerifier(self.weights / "ViT-B-32.pt")
        final_confidence = float(self.config.get("final_confidence", CONFIDENCE))
        custom = self.config.get("final_confidence_by_class", dict.fromkeys(NAMES, final_confidence))
        if set(custom) != set(NAMES):
            raise ValueError("Рабочие пороги должны охватывать четыре целевых класса.")
        final_thresholds = {name: float(custom[name]) for name in NAMES}
        if not all(CONFIDENCE <= cutoff <= 1 for cutoff in final_thresholds.values()):
            raise ValueError("Рабочие пороги должны быть не ниже порога отбора кандидатов и не выше 1.")
        settings = {"name": self.config.get("name", "RF-DETR Nano v6 + CLIP ViT-B/32"),
                    "confidence": min(final_thresholds.values()), "confidence_by_class": final_thresholds,
                    "proposal_confidence": CONFIDENCE,
                    "nms_iou": NMS_IOU, "clip_margin": MARGIN,
                    "detector_sha256": expected, "clip_sha256": clip.config["sha256"],
                    "hand_mask_sha256": WEIGHTS["deeplab-hands.safetensors"], "device": "cpu"}
        if self.config.get("banana_refinement"):
            settings["banana_refinement"] = {"crop_sizes": [384, 512], "max_new_boxes": 1}
        if self.config.get("banana_detector_file"):
            settings["banana_detector_sha256"] = self.config.get("banana_detector_sha256")
            settings["final_cross_model_nms_iou"] = NMS_IOU
        if self.dark_exposure:
            settings["dark_exposure"] = self.dark_exposure
        return torch, detector, clip, settings

    def predict(self, photo):
        boxes, settings, duration_ms, _ = self.predict_ranked(photo)
        return boxes, settings, duration_ms

    def predict_ranked(self, photo):
        with self.lock:
            torch, detector, clip, settings = self.models
            banana_detector = self.banana_detector
            start = perf_counter()
            if self.dark_exposure:
                photo, _ = correct_if_dark(photo, **self.dark_exposure)
            with torch.inference_mode():
                ranked = detector.detect(photo)
                proposals = detector.suppress(ranked)
                confirmed, _ = detector.confirm(photo, proposals)
                boxes, _ = clip.filter(photo, confirmed)
                if banana_detector is not None:
                    banana = NAMES.index("banana")
                    banana_ranked = banana_detector.detect(photo)
                    banana_proposals = banana_detector.suppress(banana_ranked)
                    banana_confirmed, _ = banana_detector.confirm(photo, banana_proposals)
                    ranked = [box for box in ranked if box.category != banana]
                    ranked.extend(box for box in banana_ranked if box.category == banana)
                    boxes = [box for box in boxes if box.category != banana]
                    boxes.extend(box for box in banana_confirmed if box.category == banana)
                thresholds = settings["confidence_by_class"]
                boxes = [box for box in boxes if box.confidence >= thresholds[NAMES[box.category]]]
                if banana_detector is not None:
                    boxes = detector.suppress(boxes)
                if self.config.get("banana_refinement"):
                    from .banana_refine import recover_banana

                    boxes = recover_banana((banana_detector or detector).fruit, photo, boxes, thresholds["banana"])
            duration_ms = round((perf_counter() - start) * 1000)
        return boxes, settings, duration_ms, ranked


class Records:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, saved_at TEXT,
                    result TEXT NOT NULL, image BLOB NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS analyses_saved_at ON analyses(saved_at)")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, result, image):
        moment = datetime.now(timezone.utc)
        record_id = uuid4().hex
        with self.connect() as db:
            cutoff = (moment - timedelta(hours=24)).isoformat()
            db.execute("DELETE FROM analyses WHERE saved_at IS NULL AND created_at < ?", (cutoff,))
            db.execute("INSERT INTO analyses VALUES (?, ?, NULL, ?, ?)",
                       (record_id, moment.isoformat(), json.dumps(result, ensure_ascii=False), image))
        return self.get(record_id)

    def save(self, record_id):
        with self.connect() as db:
            db.execute("UPDATE analyses SET saved_at = COALESCE(saved_at, ?) WHERE id = ?",
                       (datetime.now(timezone.utc).isoformat(), record_id))
        return self.get(record_id)

    def get(self, record_id):
        with self.connect() as db:
            row = db.execute("SELECT id, created_at, saved_at, result FROM analyses WHERE id = ?",
                             (record_id,)).fetchone()
        if row is None:
            abort(404, "Запись не найдена.")
        return self.as_result(row)

    def image(self, record_id):
        with self.connect() as db:
            row = db.execute("SELECT image FROM analyses WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            abort(404, "Фото не найдено.")
        return row["image"]

    def history(self, record_id=None):
        with self.connect() as db:
            if record_id is None:
                rows = db.execute("""
                    SELECT id, created_at, saved_at, result FROM analyses
                    WHERE saved_at IS NOT NULL ORDER BY saved_at DESC, id DESC
                """).fetchall()
            else:
                rows = db.execute("""
                    SELECT id, created_at, saved_at, result FROM analyses
                    WHERE saved_at IS NOT NULL AND id = ?
                """, (record_id,)).fetchall()
                if not rows:
                    abort(404, "Сохранённая запись не найдена.")
        return [self.as_result(row) for row in rows]

    @staticmethod
    def as_result(row):
        return {**json.loads(row["result"]), "id": row["id"], "created_at": row["created_at"],
                "saved_at": row["saved_at"], "image_url": f"/api/analyses/{row['id']}/image"}


def export_csv(records):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("id", "saved_at", "file_name", "width", "height", "total",
                     *NAMES, "class", "confidence", "x1", "y1", "x2", "y2"))
    for item in records:
        name = item["file_name"]
        if name.lstrip()[:1] in ("=", "+", "-", "@"):
            name = "'" + name
        common = (item["id"], item["saved_at"], name, item["width"], item["height"], item["total"],
                  *(item["counts"][key] for key in NAMES))
        for box in item["detections"]:
            writer.writerow((*common, box["class"], box["confidence"], *box["xyxy"]))
        if not item["detections"]:
            writer.writerow((*common, "", "", "", "", "", ""))
    return buffer.getvalue().encode("utf-8-sig")


def create_app(weights, database, *, pipeline=None, config=None):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=MAX_UPLOAD + 128 * 1024, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
    records = Records(Path(database))
    detector = pipeline if pipeline is not None else FruitPipeline(Path(weights), config)

    @app.get("/")
    def index():
        return render_template("fruit_web.html", classes=list(zip(NAMES, RUSSIAN, strict=True)))

    @app.post("/api/analyses")
    def analyze():
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            abort(400, "Выберите фото JPEG или PNG.")
        data = upload.stream.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            abort(413, "Фото превышает 25 МБ.")
        try:
            photo, _ = decode_image(data)
        except ValueError as error:
            abort(400, str(error))
        try:
            boxes, settings, duration_ms = detector.predict(photo)
        except (OSError, ValueError):
            app.logger.exception("Fruit pipeline failed")
            abort(503, "Модель недоступна. Проверьте файлы весов и журнал запуска.")
        file_name = upload.filename.replace("\\", "/").rsplit("/", 1)[-1]
        file_name = "".join(c for c in file_name if c.isprintable())[:240] or "Фото"
        result = {"file_name": file_name, "width": photo.width, "height": photo.height,
                  "counts": counts(boxes), "total": len(boxes), "detections": [b.as_dict() for b in boxes],
                  "model": settings, "duration_ms": duration_ms}
        photo.thumbnail((1800, 1800))
        return jsonify(records.create(result, encode_image(photo, "JPEG"))), 201

    @app.post("/api/analyses/<record_id>/save")
    def save(record_id):
        return jsonify(records.save(record_id))

    @app.get("/api/analyses/<record_id>/image")
    def show_image(record_id):
        return send_file(BytesIO(records.image(record_id)), mimetype="image/jpeg", max_age=0)

    @app.get("/api/history")
    def history():
        items = records.history()
        return jsonify([{key: value for key, value in item.items() if key != "detections"} for item in items])

    @app.get("/api/history/<record_id>")
    def history_item(record_id):
        return jsonify(records.history(record_id)[0])

    @app.get("/api/export/<format_name>")
    @app.get("/api/export/<format_name>/<record_id>")
    def export(format_name, record_id=None):
        if format_name not in ("json", "csv"):
            abort(404)
        items = records.history(record_id)
        if format_name == "json":
            result = items[0] if record_id else items
            data = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode()
            mimetype = "application/json"
        else:
            data = export_csv(items)
            mimetype = "text/csv"
        name = f"fruitlab-{record_id or 'history'}.{format_name}"
        return send_file(BytesIO(data), as_attachment=True, download_name=name, mimetype=mimetype)

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(413)
    @app.errorhandler(503)
    def client_error(error):
        message = "Фото превышает 25 МБ." if error.code == 413 else error.description
        return jsonify(error=message), error.code

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(".fruitlab/pretrained/v6"))
    parser.add_argument("--database", type=Path, default=Path(".fruitlab/web/fruitlab.sqlite3"))
    parser.add_argument("--config", type=Path, default=Path("configs/release.json"))
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()
    app = create_app(options.weights, options.database, config=json.loads(options.config.read_bytes()))
    app.run(host="127.0.0.1", port=options.port)


if __name__ == "__main__":
    main()

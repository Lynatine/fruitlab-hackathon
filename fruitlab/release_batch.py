"""Run the web application's fixed pipeline on a folder of JPEG/PNG photos."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import mean, median
import sys
from time import perf_counter

from .core import NAMES, counts, decode_image, image_paths, write_json
from .dataset import Frame, read_labels
from .metrics import coco_metrics, coco_records, operating_metrics
from .web import FruitPipeline


OUTPUT_FILES = ("predictions.json", "predictions.coco.json", "images.coco.json",
                "ranked.coco.json", "run.json")


def run_batch(images, output, pipeline, *, labels=None, config_sha256=None):
    """Run a single release on all photos and write the run summary last."""
    paths = image_paths(images)
    if not paths:
        raise ValueError(f"В папке {images} нет фотографий JPEG или PNG.")
    if any((output / name).exists() for name in OUTPUT_FILES):
        raise ValueError("Укажите новую папку результатов. В этой уже есть файлы прогона.")
    relative_paths = [path.relative_to(images) for path in paths]
    label_names = [path.with_suffix(".txt") for path in relative_paths]
    if labels is not None and len(set(label_names)) != len(label_names):
        raise ValueError("Несколько фотографий соответствуют одному файлу разметки YOLO.")

    start = perf_counter()
    fingerprint = sha256()
    predictions, image_manifest, working_frames, raw_frames, timings = [], [], [], [], []
    model = None
    for image_id, (path, relative, label_name) in enumerate(zip(paths, relative_paths, label_names), 1):
        content = path.read_bytes()
        try:
            photo, _ = decode_image(content)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        image_sha = sha256(content).hexdigest()
        label = labels / label_name if labels is not None else None
        truth = read_labels(label, *photo.size) if label else ()
        label_sha = sha256(label.read_bytes()).hexdigest() if label else None
        name = relative.as_posix()
        fingerprint.update(json.dumps([name, image_sha, label_sha], ensure_ascii=False).encode() + b"\n")

        detections, settings, duration_ms, ranked = pipeline.predict_ranked(photo)
        if model is not None and model != settings:
            raise ValueError("Конфигурация модели изменилась в ходе прогона.")
        model = dict(settings)
        frame = Frame(name, *photo.size, truth, tuple(detections))
        working_frames.append(frame)
        raw_frames.append(Frame(name, *photo.size, truth, tuple(ranked)))
        timings.append(duration_ms)
        image_manifest.append({"id": image_id, "file_name": name, "width": photo.width, "height": photo.height,
                               "sha256": image_sha})
        row = {"image_id": image_id, "file_name": name, "image_sha256": image_sha, "width": photo.width,
               "height": photo.height, "total": len(detections), "counts": counts(detections),
               "detections": [box.as_dict() for box in detections], "duration_ms": duration_ms}
        if label:
            row.update(label_sha256=label_sha, truth_total=len(truth), truth_counts=counts(truth))
        predictions.append(row)

    report = {
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "images": len(predictions),
        "dataset_sha256": fingerprint.hexdigest(),
        "release_config_sha256": config_sha256,
        "model": model,
        "machine": {"platform": platform.platform(), "architecture": platform.machine(),
                    "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                    "python": platform.python_version()},
        "timing": {"inference_mean_ms": round(mean(timings), 2), "inference_median_ms": median(timings),
                   "wall_seconds_including_model_load_and_inputs": round(perf_counter() - start, 3)},
        "outputs": {
            "per_image": "predictions.json",
            "coco_images_and_categories": "images.coco.json",
            "coco_working": "predictions.coco.json",
            "coco_raw_ranked": "ranked.coco.json",
        },
    }
    if labels is not None:
        working = operating_metrics(working_frames, model["confidence"])
        if "confidence_by_class" in model:
            working["confidence_by_class"] = model["confidence_by_class"]
        working["count_mae_per_image_and_class"] = mean(row["count_mae"] for row in working["per_class"].values())
        report["metrics"] = {
            "working_point": working,
            "ap_working_predictions": coco_metrics(working_frames),
            "ap_raw_detector_ranked_before_nms_and_verifiers": coco_metrics(raw_frames),
        }

    write_json(output / "predictions.json", predictions)
    write_json(output / "images.coco.json",
               {"images": image_manifest, "categories": [{"id": i, "name": class_name}
                                                             for i, class_name in enumerate(NAMES, 1)]})
    write_json(output / "predictions.coco.json", coco_records(working_frames))
    write_json(output / "ranked.coco.json", coco_records(raw_frames))
    write_json(output / "run.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Папка фотографий")
    parser.add_argument("--labels", type=Path, help="Папка TXT-разметки YOLO с теми же относительными именами")
    parser.add_argument("--output", type=Path, required=True, help="Новая папка для результатов")
    parser.add_argument("--weights", type=Path, default=Path(".fruitlab/pretrained/v6"))
    parser.add_argument("--config", type=Path, default=Path("configs/release.json"))
    args = parser.parse_args(argv)
    local_sources = Path(".fruitlab/source")
    for package in ("clip", "rfdetr-train"):
        source = local_sources / package
        if source.is_dir():
            sys.path.insert(0, str(source.resolve()))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".fruitlab/web/matplotlib").resolve()))
    try:
        config = args.config.read_bytes()
        pipeline = FruitPipeline(args.weights, json.loads(config))
        report = run_batch(args.images, args.output, pipeline, labels=args.labels,
                           config_sha256=sha256(config).hexdigest())
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка прогона: {error}\n")
    print(f"Обработано фото: {report['images']}. Отчёт: {args.output / 'run.json'}")


if __name__ == "__main__":
    main()

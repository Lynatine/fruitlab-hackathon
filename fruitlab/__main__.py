import argparse
from dataclasses import replace
from hashlib import sha256 as sha256_digest
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
import sys
from time import perf_counter

from .core import NAMES, counts, decode_image, image_paths, sha256, write_json
from .dataset import DEFAULT_DATASET, Frame, audit_dataset, import_scenes, read_labels
from .detector import DEFAULT_MODEL, DEFAULT_PRETRAINED, Detector, ModelConfig, load_detector, yolo
from .metrics import coco_metrics, coco_records, operating_metrics, select_threshold
from .photo import process_photo


def show(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def photo(args):
    if args.config is None:
        weights = args.weights or DEFAULT_PRETRAINED
        if not weights.is_file():
            raise ValueError(f"Не найдены веса {weights}. Команда загрузки есть в README.md.")
        threshold = 0.25 if args.confidence is None else args.confidence
        config = ModelConfig(weights, sha256(weights), confidence=threshold, pretrained=True)
        detector = Detector(config, args.device)
    else:
        if args.confidence is not None:
            raise ValueError("Порог для --config берётся из файла конфигурации модели.")
        detector = load_detector(args.config, args.device)
    settings = detector.config.settings()
    mode = settings.get("strategy", "pretrained-baseline" if detector.config.pretrained else "calibrated")
    result, image, report = process_photo(args.image, args.output, detector, mode=mode)
    show({"counts": result["counts"], "annotated_image": str(image), "report": str(report)})


def train(args):
    audit = audit_dataset(args.dataset)
    if audit["problems"]:
        show(audit)
        raise ValueError("Устраните замечания к датасету перед обучением.")
    args.output.mkdir(parents=True)
    # JSON is a subset of YAML and keeps paths with spaces and Unicode portable.
    data_config = args.output / "dataset.yaml"
    write_json(data_config, {"path": str(args.dataset.resolve()), "train": "images/train",
                             "val": "images/val", "names": list(NAMES)})
    write_json(args.output / "dataset-audit.json", audit)
    model = yolo()(str(args.pretrained))
    from ultralytics.utils import LOGGER

    handler = logging.FileHandler(args.output / "train.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
    try:
        model.train(data=str(data_config.resolve()), project=str(args.output.parent.resolve()),
                    name=args.output.name, exist_ok=True, epochs=args.epochs, imgsz=args.imgsz,
                    batch=args.batch, device=args.device, seed=42, workers=0, plots=True,
                    mosaic=0.5, close_mosaic=5)
    finally:
        LOGGER.removeHandler(handler)
        handler.close()
    print(f"Лучшие веса: {args.output / 'weights' / 'best.pt'}")


def infer_folder(images, detector, labels=None):
    paths = image_paths(images)
    if not paths:
        raise ValueError(f"В {images} не найдено фото JPEG/PNG.")
    frames = []
    seconds = 0.0
    dataset_digest = sha256_digest(b"labeled\n" if labels else b"unlabeled\n")
    for path in paths:
        name = path.relative_to(images).as_posix()
        image_bytes = path.read_bytes()
        image, _ = decode_image(image_bytes)
        truth = read_labels((labels / name).with_suffix(".txt"), *image.size) if labels else ()
        fingerprint = [name, sha256_digest(image_bytes).hexdigest(),
                       sorted((box.category, box.xyxy) for box in truth)]
        dataset_digest.update((json.dumps(fingerprint, separators=(",", ":")) + "\n").encode())
        started = perf_counter()
        predictions = detector.predict(image)
        seconds += perf_counter() - started
        frames.append(Frame(name, *image.size, truth, tuple(predictions)))
        print(f"[{len(frames)}/{len(paths)}] {name}", file=sys.stderr)
    return frames, seconds, dataset_digest.hexdigest()


def run_report(frames, seconds, detector, config, dataset_digest):
    return {"images": len(frames), "dataset_sha256": dataset_digest,
            "model": config.settings(), "weights_file": detector.weights_file, "device": detector.device,
            "software": {"python": platform.python_version(), "torch": version("torch"),
                         "ultralytics": version("ultralytics"), "numpy": version("numpy"),
                         "opencv": version("opencv-python"), "pycocotools": version("pycocotools")},
            "computer": {"machine": platform.machine(), "system": platform.platform(),
                         "processor": platform.processor()},
            "mean_inference_ms": round(1000 * seconds / len(frames), 2)}


def calibrate(args):
    if args.config.exists():
        raise ValueError(f"{args.config} уже существует. Выберите имя для новой версии модели.")
    audit = audit_dataset(args.dataset)
    if audit["problems"]:
        show(audit)
        raise ValueError("Перед подбором порога нужен полный обучающий и проверочный набор.")
    config = ModelConfig(args.weights, sha256(args.weights), imgsz=args.imgsz)
    detector = Detector(config, args.device)
    frames, seconds, dataset_digest = infer_folder(args.dataset / "images" / "val", detector,
                                                   args.dataset / "labels" / "val")
    confidence, grid = select_threshold(frames, config.confidence, config.ap_floor)
    config = replace(config, confidence=confidence)
    report = {**run_report(frames, seconds, detector, config, dataset_digest), "dataset": "own-validation",
              "negative_images": sum(not frame.truth for frame in frames), **coco_metrics(frames),
              **operating_metrics(frames, confidence), "threshold_search": grid}
    write_json(args.report, report)
    config.save(args.config)
    show({key: value for key, value in report.items() if key != "threshold_search"})


def batch(args):
    detector = load_detector(args.config, args.device)
    config = detector.config
    frames, seconds, dataset_digest = infer_folder(args.images, detector, args.labels)
    report = {
        **run_report(frames, seconds, detector, config, dataset_digest),
        "dataset": args.name,
        "inputs": {
            "images": str(args.images),
            "labels": str(args.labels) if args.labels else None,
            "config": str(args.config),
            "output": str(args.output),
        },
    }
    if args.labels:
        report.update({"negative_images": sum(not frame.truth for frame in frames), **coco_metrics(frames),
                       **operating_metrics(frames, config.confidence)})

    results = []
    for i, frame in enumerate(frames, 1):
        working = [box for box in frame.predictions if box.confidence >= config.confidence]
        entry = {"id": i, "file_name": frame.name, "width": frame.width, "height": frame.height,
                 "counts": counts(working), "detections": [box.as_dict() for box in working]}
        if args.labels:
            entry["expected_counts"] = counts(frame.truth)
        results.append(entry)
    write_json(args.output / "predictions.json", {"model": config.settings(), "images": results})
    write_json(args.output / "predictions.coco.json", coco_records(frames))
    write_json(args.output / "run.json", report)
    show(report)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m fruitlab")
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("photo", help="Детекция на одном фото с сохранением рамок и JSON")
    single.add_argument("image", type=Path)
    single.add_argument("--output", type=Path, default=Path("runs/photo"))
    single.add_argument("--confidence", type=float, help="Порог для предобученных весов, по умолчанию 0.25")
    model_source = single.add_mutually_exclusive_group()
    model_source.add_argument("--weights", type=Path, help="Предобученные веса с четырьмя нужными классами")
    model_source.add_argument("--config", type=Path, help="Конфигурация модели с фиксированным порогом")
    ingest = commands.add_parser("import", help="Импорт train/<серия> и val/<серия>")
    ingest.add_argument("source", type=Path)
    audit = commands.add_parser("check-data", help="Проверка разметки и минимумов из ТЗ")
    fit = commands.add_parser("train", help="Дообучение на размеченных данных")
    fit.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED)
    fit.add_argument("--epochs", type=int, default=30)
    fit.add_argument("--batch", type=int, default=8)
    fit.add_argument("--output", type=Path, default=Path("runs/own-train"))
    tune = commands.add_parser("calibrate", help="Метрики собственного val и фиксация весов и порога")
    tune.add_argument("--weights", type=Path, required=True)
    tune.add_argument("--report", type=Path, default=Path("runs/own-validation.json"))
    predict = commands.add_parser("batch", help="Прогон с зафиксированной конфигурацией")
    predict.add_argument("images", type=Path)
    predict.add_argument("--labels", type=Path)
    predict.add_argument("--name", default="organizers")
    predict.add_argument("--output", type=Path, default=Path("runs/organizers"))
    compare = commands.add_parser("compare", help="Сравнение двух run.json на одном размеченном наборе")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--output", type=Path)
    for command in (ingest, audit, fit, tune):
        command.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    for command in (tune, predict):
        command.add_argument("--config", type=Path, default=DEFAULT_MODEL)
    for command in (single, fit, tune, predict):
        command.add_argument("--device", default="cpu")
    for command in (fit, tune):
        command.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args(argv)
    try:
        match args.command:
            case "photo":
                photo(args)
            case "import":
                show(import_scenes(args.source, args.dataset))
            case "check-data":
                result = audit_dataset(args.dataset)
                show(result)
                return int(bool(result["problems"]))
            case "train":
                train(args)
            case "calibrate":
                calibrate(args)
            case "batch":
                batch(args)
            case "compare":
                from .compare import compare_reports

                comparison = compare_reports(json.loads(args.reference.read_text(encoding="utf-8")),
                                             json.loads(args.candidate.read_text(encoding="utf-8")))
                if args.output:
                    write_json(args.output, comparison)
                show(comparison)
    except (OSError, ValueError, KeyError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

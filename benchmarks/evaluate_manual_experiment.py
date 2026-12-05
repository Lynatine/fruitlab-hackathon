"""Compare v6 and adaptations to manually annotated images on clean and synthetic stress copies."""

import argparse
from collections import defaultdict
from hashlib import sha256 as digest
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from benchmarks.audit_fruit_v6 import CONFIDENCE, NMS_IOU, FruitV6, summary
from benchmarks.orange_clip_verifier import OrangeCLIPVerifier
from benchmarks.prepare_manual_experiment import decode
from fruitlab.core import Box, NAMES, image_paths, sha256, write_json
from fruitlab.dataset import Frame, read_labels
from fruitlab.metrics import operating_metrics


PROFILES = {
    "clean": {},
    "low_light": {"gamma": 1.65, "brightness": 0.80},
    "motion_noise": {"motion_kernel": 5, "noise_std_255": 8, "seed": 20261205},
}


def perturb(photo, profile, name):
    if profile == "clean":
        return photo
    rgb = np.asarray(photo, dtype=np.float32)
    if profile == "low_light":
        spec = PROFILES[profile]
        result = np.power(rgb / 255, spec["gamma"]) * spec["brightness"] * 255
    else:
        spec = PROFILES[profile]
        token = f'{spec["seed"]}:{name}'.encode()
        rng = np.random.default_rng(int.from_bytes(digest(token).digest()[:8]))
        size = spec["motion_kernel"]
        kernel = np.zeros((size, size), dtype=np.float32)
        kernel[size // 2, :] = 1 / size
        angle = rng.uniform(-60, 60)
        rotation = cv2.getRotationMatrix2D(((size - 1) / 2, (size - 1) / 2), angle, 1)
        kernel = cv2.warpAffine(kernel, rotation, (size, size))
        kernel /= kernel.sum()
        result = cv2.filter2D(rgb, -1, kernel) + rng.normal(0, spec["noise_std_255"], rgb.shape)
    return Image.fromarray(np.rint(result).clip(0, 255).astype(np.uint8))


def coco_frames(val):
    manifest = json.loads((val / "_annotations.coco.json").read_bytes())
    boxes = defaultdict(list)
    for label in manifest["annotations"]:
        x, y, w, h = label["bbox"]
        boxes[label["image_id"]].append(Box(label["category_id"] - 1, (x, y, x + w, y + h)))
    for photo in manifest["images"]:
        yield photo["file_name"], val / photo["file_name"], tuple(boxes[photo["id"]])


def public_frames(dataset):
    for path in image_paths(dataset / "images"):
        relative = path.relative_to(dataset / "images")
        image, _, _ = decode(path.read_bytes())
        labels = (dataset / "labels" / relative).with_suffix(".txt")
        yield str(relative), path, read_labels(labels, *image.size)


def evaluate(model, clip, frames, profiles):
    reports = {}
    rows = []
    for profile in profiles:
        all_predictions = []
        timings = []
        for index, (name, path, boxes) in enumerate(frames, 1):
            image, _, _ = decode(path.read_bytes())
            view = perturb(image, profile, name)
            started = perf_counter()
            detected = model.suppress(model.detect(view))
            confirmed, _ = model.confirm(view, detected)
            final, _ = clip.filter(view, confirmed)
            timings.append(perf_counter() - started)
            all_predictions.append(Frame(name, image.width, image.height, boxes, tuple(final)))
            rows.append({"profile": profile, "file": name, "truth": [box.as_dict() for box in boxes],
                         "prediction": [box.as_dict() for box in final]})
            if index % 20 == 0 or index == len(frames):
                print(f"{profile}: {index}/{len(frames)}", flush=True)
        backgrounds = [frame for frame in all_predictions if not frame.truth]
        metrics = summary(all_predictions)
        if backgrounds:
            metrics["background_count_mae"] = operating_metrics(backgrounds, CONFIDENCE)["count_mae"]
        metrics["median_seconds_per_image"] = median(timings)
        reports[profile] = metrics
    return reports, rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    datasets = parser.add_mutually_exclusive_group(required=True)
    datasets.add_argument("--val-coco-directory", type=Path)
    datasets.add_argument("--public-dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), nargs="+", default=list(PROFILES))
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = FruitV6(args.weights, args.checkpoint)
    clip = OrangeCLIPVerifier(args.weights / "ViT-B-32.pt")
    frames = list(coco_frames(args.val_coco_directory) if args.val_coco_directory
                  else public_frames(args.public_dataset))
    if not frames:
        parser.error("Evaluation split is empty.")
    scores, predictions = evaluate(model, clip, frames, args.profile)
    files = [(name, sha256(path), [box.as_dict() for box in labels]) for name, path, labels in frames]
    write_json(args.output / "predictions.json", predictions)
    write_json(args.output / "run.json", {
        "detector_sha256": sha256(args.checkpoint or args.weights / "rf-detr-nano-clean.pth"),
        "data_sha256": digest(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "confidence": CONFIDENCE, "nms_iou": NMS_IOU, "clip": clip.config,
        "ap_scope": "final_predictions_after_operating_threshold_and_filters",
        "stress_profiles": {name: PROFILES[name] for name in args.profile},
        "scores": scores,
    })


if __name__ == "__main__":
    main()

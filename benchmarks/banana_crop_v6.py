"""Evaluate a local second pass around v6 banana detections with frozen weights."""

import argparse
from collections import Counter
from hashlib import sha256 as digest
import json
from math import ceil, floor
from pathlib import Path

from scipy.optimize import linear_sum_assignment
import torch
from rfdetr import RFDETR
from torchvision.ops import nms

from benchmarks.audit_fruit_v6 import CONFIDENCE, NMS_IOU, WEIGHTS
from fruitlab.core import Box, NAMES, decode_image, sha256, write_json
from fruitlab.dataset import Frame, read_labels
from fruitlab.metrics import coco_metrics, iou, operating_metrics


BANANA = NAMES.index("banana")
SIZES = (384, 512)


def fruit_region(bananas, width, height, padding=(.20, .50)):
    left = min(box.xyxy[0] for box in bananas)
    top = min(box.xyxy[1] for box in bananas)
    right = max(box.xyxy[2] for box in bananas)
    bottom = max(box.xyxy[3] for box in bananas)
    horizontal = (right - left) * padding[0]
    vertical = (bottom - top) * padding[1]
    return (max(0, floor(left - horizontal)), max(0, floor(top - vertical)),
            min(width, ceil(right + horizontal)), min(height, ceil(bottom + vertical)))


def truncated(box, region, width, height):
    x1, y1, x2, y2 = box.xyxy
    left, top, right, bottom = region
    x_margin, y_margin = (right - left) * .025, (bottom - top) * .025
    return ((left > 0 and x1 < left + x_margin) or (top > 0 and y1 < top + y_margin)
            or (right < width and x2 > right - x_margin) or (bottom < height and y2 > bottom - y_margin))


def predict_region(model, image, region, size, category=BANANA):
    left, top, _, _ = region
    detections = model.predict(image.crop(region), shape=(size, size), threshold=CONFIDENCE,
                               include_source_image=False, antialias=True)
    if not len(detections):
        return ()
    keep = nms(torch.as_tensor(detections.xyxy), torch.as_tensor(detections.confidence), NMS_IOU)
    result = []
    for index in keep.tolist():
        if detections.data["class_name"][index] != NAMES[category]:
            continue
        x1, y1, x2, y2 = map(float, detections.xyxy[index])
        box = Box(category, (x1 + left, y1 + top, x2 + left, y2 + top), float(detections.confidence[index]))
        if not truncated(box, region, *image.size):
            result.append(box)
    return tuple(result)


def has_matches(required, proposed, minimum_iou):
    if not required or not proposed or len(required) > len(proposed):
        return False
    scores = [[iou(first, second) >= minimum_iou for second in proposed] for first in required]
    rows, columns = linear_sum_assignment(scores, maximize=True)
    return all(scores[row][column] for row, column in zip(rows, columns))


def new_crop_boxes(model, image, original, category=BANANA):
    padding = (.20, .50) if category == BANANA else (.30, .30)
    region = fruit_region(original, *image.size, padding)
    proposals = {size: predict_region(model, image, region, size, category) for size in SIZES}
    primary, secondary = (proposals[size] for size in SIZES)
    single = len(primary) > len(original) and has_matches(original, primary, .25)
    agreement = single and len(primary) == len(secondary) and has_matches(primary, secondary, .50)
    return region, proposals, single, agreement


def new_banana_boxes(model, image, original):
    return new_crop_boxes(model, image, original)


def group_close_boxes(boxes):
    remaining = list(boxes)
    while remaining:
        group = [remaining.pop(0)]
        for box in group:
            a, b, c, d = box.xyxy
            width, height = c - a, d - b
            nearby = []
            for other in remaining:
                x, y, z, w = other.xyxy
                if (max(a - z, x - c) <= .2 * min(width, z - x)
                        and max(b - w, y - d) <= .2 * min(height, w - y)):
                    nearby.append(other)
            for other in nearby:
                remaining.remove(other)
            group.extend(nearby)
        yield tuple(group)


def zoom_close_fruit(model, image, original):
    output = list(original)
    accepted = []
    for category, name in enumerate(NAMES):
        for group in group_close_boxes(box for box in original if box.category == category):
            region, crops, _, agreement = new_crop_boxes(model, image, group, category)
            if not agreement:
                continue
            replacement = crops[SIZES[0]]
            outside = [box for box in output if box.category == category and box not in group]
            if any(iou(old, new) >= .5 for old in outside for new in replacement):
                continue
            for old in group:
                output.remove(old)
            output.extend(replacement)
            accepted.append({"class": name, "roi": region, "before": len(group), "after": len(replacement)})
    return output, accepted


def describe(frames):
    metrics = {**operating_metrics(frames, CONFIDENCE), **coco_metrics(frames), "images": len(frames)}
    metrics["exact_total"] = sum(len(f.truth) == len(f.predictions) for f in frames)
    metrics["banana_exact"] = sum(sum(b.category == BANANA for b in f.truth)
                                  == sum(b.category == BANANA for b in f.predictions) for f in frames)
    metrics["banana_boxes_on_negative_images"] = sum(sum(b.category == BANANA for b in f.predictions)
                                                      for f in frames if not f.truth)
    return metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-key", default="confirmed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint_hash = sha256(args.weights)
    if checkpoint_hash != WEIGHTS["rf-detr-nano-clean.pth"]:
        parser.error("The verified original v6 detector checkpoint is required.")
    model = RFDETR.from_checkpoint(args.weights, device="cpu", trust_checkpoint=False)
    torch.set_num_threads(2)
    frames = {name: [] for name in ("original", "single_384", "agreement_384_512")}
    rows = []
    for row in json.loads(args.reference.read_text()):
        name = row["file_name"]
        data = (args.dataset / "images" / name).read_bytes()
        if digest(data).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Reference image hash mismatch: {name}")
        image, _ = decode_image(data)
        truth = read_labels((args.dataset / "labels" / name).with_suffix(".txt"), *image.size)
        if [b.as_dict() for b in truth] != row["ground_truth"]:
            raise ValueError(f"Reference annotation mismatch: {name}")
        baseline = tuple(map(Box.from_dict, row[args.reference_key]))
        bananas = tuple(b for b in baseline if b.category == BANANA)
        remaining = tuple(b for b in baseline if b.category != BANANA)
        region, proposals, single, agreement = new_banana_boxes(model, image, bananas) if bananas else (None, {}, False, False)
        refined = remaining + proposals[SIZES[0]] if single else baseline
        outputs = {"original": baseline, "single_384": refined, "agreement_384_512": refined if agreement else baseline}
        for variant, boxes in outputs.items():
            frames[variant].append(Frame(name, *image.size, truth, boxes))
        rows.append({"file_name": name, "image_sha256": row["image_sha256"], "roi": region,
                     "width": image.width, "height": image.height, "ground_truth": row["ground_truth"],
                     "crop_predictions": {size: [b.as_dict() for b in boxes] for size, boxes in proposals.items()},
                     **{variant: [b.as_dict() for b in boxes] for variant, boxes in outputs.items()}})
    report = {}
    for variant, all_frames in frames.items():
        groups = {"all": all_frames,
                  "banana_frames": [f for f in all_frames if any(b.category == BANANA for b in f.truth)],
                  "multiple_banana_frames": [f for f in all_frames if Counter(b.category for b in f.truth)[BANANA] >= 2]}
        report[variant] = {key: describe(group) for key, group in groups.items() if group}
    write_json(args.output / "predictions.json", rows)
    write_json(args.output / "run.json", {"checkpoint_sha256": checkpoint_hash, "reference_sha256": sha256(args.reference),
                                         "reference_key": args.reference_key,
                                         "confidence": CONFIDENCE, "nms_iou": NMS_IOU, "metrics": report})


if __name__ == "__main__":
    main()

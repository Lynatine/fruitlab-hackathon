"""Replay Fruit Hackathon v6 with trusted model libraries and a local labeled dataset."""

import argparse
from collections import Counter
from hashlib import sha256 as digest
import json
from math import ceil, floor
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.ops import nms
from torchvision.transforms.functional import normalize, to_tensor
from rfdetr import RFDETR

from fruitlab.core import Box, NAMES, decode_image, image_paths, sha256, write_json
from fruitlab.dataset import Frame, read_labels
from fruitlab.metrics import coco_metrics, iou, operating_metrics


CONFIDENCE = 0.35
NMS_IOU = 0.70
ANCHOR = 0.65
WEIGHTS = {
    "rf-detr-nano-clean.pth": "6627382f779f9a837e51de55453affb36c16949c86733a96ad623ca6eaf1cf34",
    "deeplab-hands.safetensors": "934d84eb92bf7d8b3cb9524995d39f9948263a86be43b858bd337ddbf5c2b1fe",
}


def bounds(box, width, height):
    x1, y1, x2, y2 = box.xyxy
    return np.s_[max(0, floor(y1)):min(height, ceil(y2)), max(0, floor(x1)):min(width, ceil(x2))]


def covered_anchor_fraction(anchor, suspect):
    ax1, ay1, ax2, ay2 = anchor.xyxy
    bx1, by1, bx2, by2 = suspect.xyxy
    area = (ax2 - ax1) * (ay2 - ay1)
    if (bx2 - bx1) * (by2 - by1) < 1.8 * area:
        return 0.0
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    return intersection / area


def overlap_with(candidate, second_pass, threshold):
    return any(box.category == candidate.category and iou(box, candidate) >= threshold for box in second_pass)


class FruitV6:
    def __init__(self, weights, detector=None, *, hands=None):
        for name, expected in WEIGHTS.items():
            if sha256(weights / name) != expected:
                raise ValueError(f"{name} отличается от весов архива v6.")
        self.fruit = RFDETR.from_checkpoint(detector or weights / "rf-detr-nano-clean.pth",
                                          device="cpu", trust_checkpoint=False)
        if tuple(self.fruit.class_names) != NAMES:
            raise ValueError("Порядок классов не соответствует разметке.")
        if hands is not None:
            self.hands = hands
            return
        state = load_file(weights / "deeplab-hands.safetensors", device="cpu")
        aux_loss = any(key.startswith("aux_classifier.") for key in state)
        self.hands = deeplabv3_resnet50(weights=None, weights_backbone=None, num_classes=2, aux_loss=aux_loss)
        self.hands.load_state_dict(state)
        self.hands.eval()

    def detect(self, photo):
        raw = self.fruit.predict(photo, threshold=0.001, antialias=True, include_source_image=False)
        boxes = []
        for label, score, (x1, y1, x2, y2) in zip(raw.data["class_name"], raw.confidence, raw.xyxy):
            if label in NAMES and x2 > x1 >= 0 and y2 > y1 >= 0:
                boxes.append(Box(NAMES.index(label), (float(x1), float(y1), float(x2), float(y2)), float(score)))
        return boxes

    def suppress(self, ranked):
        candidates = [b for b in ranked if b.confidence >= CONFIDENCE]
        if not candidates:
            return []
        indices = nms(torch.tensor([b.xyxy for b in candidates]), torch.tensor([b.confidence for b in candidates]), NMS_IOU)
        return [candidates[i] for i in indices.tolist()]

    def confirm(self, photo, baseline):
        # The final v6 rule can only remove a weak, differently classified second box.
        if len(baseline) != 2:
            return baseline, False
        anchor, suspect = baseline
        if not anchor.confidence >= ANCHOR > suspect.confidence or anchor.category == suspect.category:
            return baseline, False
        if covered_anchor_fraction(anchor, suspect) < 0.75:
            return baseline, False

        resized = photo.resize((256, 256), Image.Resampling.BILINEAR)
        tensor = normalize(to_tensor(resized), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        logits = self.hands(tensor.unsqueeze(0))["out"]
        width, height = photo.size
        mask = torch.nn.functional.interpolate(logits, (height, width), mode="bilinear",
                                               align_corners=False).argmax(dim=1)[0].numpy().astype(bool)
        mask[bounds(anchor, width, height)] = False
        region = mask[bounds(suspect, width, height)]
        if not region.size or region.mean() < 0.12:
            return baseline, False
        pixels = np.array(photo)
        pixels[mask] = 128
        second_pass = self.suppress(self.detect(Image.fromarray(pixels)))
        if overlap_with(anchor, second_pass, 0.50) and not overlap_with(suspect, second_pass, 0.45):
            return [anchor], True
        return baseline, True


def summary(frames):
    metrics = {**operating_metrics(frames, CONFIDENCE), **coco_metrics(frames), "images": len(frames)}
    metrics["exact_total"] = sum(len(frame.truth) == len(frame.predictions) for frame in frames)
    metrics["exact_per_class"] = sum(Counter(b.category for b in f.truth) == Counter(b.category for b in f.predictions)
                                     for f in frames)
    return metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--detector", type=Path, help="Use a fine-tuned detector with the same v6 postprocessing.")
    parser.add_argument("--orange-clip", type=Path, help="Verify orange crops with an official CLIP ViT-B/32 checkpoint.")
    parser.add_argument("--banana-zoom", action="store_true", help="Refine banana detections with two crop scales and export their centers.")
    parser.add_argument("--fruit-zoom", action="store_true", help="Refine close fruit proposals in all four classes and export their centers.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = FruitV6(args.weights, args.detector)
    reports = {"baseline": [], "confirmed": []}
    verifier = None
    if args.orange_clip:
        from benchmarks.orange_clip_verifier import OrangeCLIPVerifier

        verifier = OrangeCLIPVerifier(args.orange_clip)
        reports["orange_clip"] = []
    if args.banana_zoom:
        from benchmarks.banana_crop_v6 import BANANA, SIZES, new_banana_boxes

        reports["banana_zoom"] = []
    if args.fruit_zoom:
        from benchmarks.banana_crop_v6 import SIZES, zoom_close_fruit

        reports["fruit_zoom"] = []
    rows = []
    fingerprint = digest(b"labeled\n")
    for path in image_paths(args.dataset / "images"):
        relative = path.relative_to(args.dataset / "images")
        name = relative.as_posix()
        data = path.read_bytes()
        image, _ = decode_image(data)
        truth = read_labels((args.dataset / "labels" / relative).with_suffix(".txt"), *image.size)
        fingerprint.update((json.dumps([name, digest(data).hexdigest(),
                                        sorted((b.category, b.xyxy) for b in truth)],
                                       separators=(",", ":")) + "\n").encode())
        ranked = model.detect(image)
        baseline = model.suppress(ranked)
        confirmed, second_pass = model.confirm(image, baseline)
        outputs = {"baseline": baseline, "confirmed": confirmed}
        decisions = {}
        if verifier:
            outputs["orange_clip"], decisions["orange_clip_decisions"] = verifier.filter(image, confirmed)
        if args.banana_zoom:
            input_boxes = outputs.get("orange_clip", confirmed)
            bananas = tuple(box for box in input_boxes if box.category == BANANA)
            region, crops, _, agreed = new_banana_boxes(model.fruit, image, bananas) if bananas else (None, {}, False, False)
            final_bananas = crops[SIZES[0]] if agreed else bananas
            outputs["banana_zoom"] = ([box for box in input_boxes if box.category != BANANA] + list(final_bananas)
                                      if agreed else input_boxes)
            decisions["banana_zoom_roi"] = region
            decisions["banana_zoom_applied"] = agreed
            decisions["banana_centers"] = [{"x": (b.xyxy[0] + b.xyxy[2]) / 2,
                                             "y": (b.xyxy[1] + b.xyxy[3]) / 2,
                                             "confidence": b.confidence} for b in final_bananas]
        if args.fruit_zoom:
            enlarged, groups = zoom_close_fruit(model.fruit, image, confirmed)
            outputs["fruit_zoom"], clip_decisions = verifier.filter(image, enlarged) if verifier else (enlarged, [])
            decisions["fruit_zoom_groups"] = groups
            decisions["fruit_zoom_clip_decisions"] = clip_decisions
            decisions["fruit_centers"] = [{"class": NAMES[b.category], "x": (b.xyxy[0] + b.xyxy[2]) / 2,
                                           "y": (b.xyxy[1] + b.xyxy[3]) / 2,
                                           "confidence": b.confidence} for b in outputs["fruit_zoom"]]
        for variant, boxes in outputs.items():
            reports[variant].append(Frame(name, *image.size, truth, tuple(boxes)))
        rows.append({"file_name": name, "image_sha256": digest(data).hexdigest(), "width": image.width,
                     "height": image.height, "ground_truth": [box.as_dict() for box in truth],
                     **{variant: [box.as_dict() for box in boxes] for variant, boxes in outputs.items()},
                     "raw": [box.as_dict() for box in ranked], "second_pass": second_pass, **decisions})
        if len(rows) % 20 == 0:
            print(f"{len(rows)} кадров", flush=True)
    if not rows:
        parser.error("В наборе нет фото.")
    write_json(args.output / "predictions.json", rows)
    write_json(args.output / "run.json", {"dataset_sha256": fingerprint.hexdigest(), "weights_sha256": WEIGHTS,
                                         "detector_sha256": sha256(args.detector) if args.detector else WEIGHTS["rf-detr-nano-clean.pth"],
                                         "ap_scope": "after_confidence_and_nms",
                                         **({"orange_clip": verifier.config} if verifier else {}),
                                         **({"banana_zoom": {"scales": SIZES, "center": "final_box_midpoint_xy_pixels"}}
                                            if args.banana_zoom else {}),
                                         **({"fruit_zoom": {"scales": SIZES, "center": "final_box_midpoint_xy_pixels"}}
                                            if args.fruit_zoom else {}),
                                         "metrics": {variant: summary(frames) for variant, frames in reports.items()}})


if __name__ == "__main__":
    main()

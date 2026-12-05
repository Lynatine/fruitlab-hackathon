from collections import Counter
from contextlib import redirect_stdout
from io import StringIO

from .core import NAMES


MATCH_IOU = 0.50


def xywh(box):
    x1, y1, x2, y2 = box.xyxy
    return [x1, y1, x2 - x1, y2 - y1]


def iou(first, second):
    ax, ay, aw, ah = xywh(first)
    bx, by, bw, bh = xywh(second)
    w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    h = max(0, min(ay + ah, by + bh) - max(ay, by))
    intersection = w * h
    return intersection / (aw * ah + bw * bh - intersection)


def operating_metrics(frames, threshold):
    truth = Counter()
    predictions = Counter()
    matches = Counter()
    errors = Counter()
    total_error = 0
    for frame in frames:
        present = Counter(box.category for box in frame.truth)
        candidates = sorted((box for box in frame.predictions if box.confidence >= threshold),
                            key=lambda box: -box.confidence)
        found = Counter(box.category for box in candidates)
        remaining = list(frame.truth)
        for box in candidates:
            same_class = ((iou(box, target), -index) for index, target in enumerate(remaining)
                          if target.category == box.category)
            overlap, neg_index = max(same_class, default=(0, 0))
            if overlap >= MATCH_IOU:
                matches[box.category] += 1
                remaining.pop(-neg_index)
        truth.update(present)
        predictions.update(found)
        total_error += abs(len(candidates) - len(frame.truth))
        errors.update({i: abs(found[i] - present[i]) for i in range(len(NAMES))})
    per_class = {}
    for i, name in enumerate(NAMES):
        tp, n_pred, n_true = matches[i], predictions[i], truth[i]
        per_class[name] = {"precision": tp / n_pred if n_pred else 0.0,
                           "recall": tp / n_true if n_true else 0.0,
                           "f1": 2 * tp / (n_pred + n_true) if n_pred + n_true else 0.0,
                           "tp": tp, "fp": n_pred - tp, "fn": n_true - tp,
                           "count_mae": errors[i] / len(frames)}
    return {"confidence": threshold, "match_iou": MATCH_IOU, "per_class": per_class,
            "macro_f1": sum(row["f1"] for row in per_class.values()) / len(NAMES),
            "count_mae": total_error / len(frames)}


def select_threshold(frames, default, floor):
    grid = {default, *(i / 1000 for i in range(50, 951, 25) if i / 1000 >= floor)}
    reports = [operating_metrics(frames, threshold) for threshold in sorted(grid)]
    best = max(reports, key=lambda report: (report["macro_f1"], -report["count_mae"],
                                           -abs(report["confidence"] - default)))
    return best["confidence"], reports


def coco_records(frames, threshold=0):
    return [{"image_id": image_id, "category_id": box.category + 1, "bbox": xywh(box),
             "score": box.confidence} for image_id, frame in enumerate(frames, 1)
            for box in frame.predictions if box.confidence >= threshold]


def coco_metrics(frames):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = [{"id": i, "file_name": frame.name, "width": frame.width, "height": frame.height}
              for i, frame in enumerate(frames, 1)]
    categories = [{"id": i, "name": name} for i, name in enumerate(NAMES, 1)]
    annotations = []
    for image_id, frame in enumerate(frames, 1):
        for box in frame.truth:
            x, y, w, h = xywh(box)
            annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                "category_id": box.category + 1, "bbox": [x, y, w, h],
                                "area": w * h, "iscrowd": 0})
    detections = []
    for i, record in enumerate(coco_records(frames), 1):
        _, _, w, h = record["bbox"]
        detections.append({**record, "id": i, "area": w * h, "iscrowd": 0})
    with redirect_stdout(StringIO()):
        gt, dt = COCO(), COCO()
        gt.dataset = {"images": images, "categories": categories, "annotations": annotations}
        dt.dataset = {"images": images, "categories": categories, "annotations": detections}
        gt.createIndex()
        dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {"map50": float(evaluator.stats[1]), "map50_95": float(evaluator.stats[0]),
            "map_classes_with_ground_truth": sorted({NAMES[row["category_id"] - 1] for row in annotations})}

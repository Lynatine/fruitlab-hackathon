"""Recover one additional banana when two crop scales confirm it."""

from scipy.optimize import linear_sum_assignment

from benchmarks.banana_crop_v6 import SIZES, group_close_boxes, new_banana_boxes

from .core import NAMES
from .metrics import iou


BANANA = NAMES.index("banana")


def recover_banana(detector, photo, boxes, cutoff):
    evidence = []
    for group in group_close_boxes(box for box in boxes if box.category == BANANA):
        _, views, _, agreed = new_banana_boxes(detector, photo, group)
        first, second = (views[size] for size in SIZES)
        if not agreed or len(first) != len(group) + 1:
            continue
        overlap = [[iou(anchor, proposal) for proposal in first] for anchor in group]
        anchors, matched = linear_sum_assignment(overlap, maximize=True)
        if not all(overlap[i][j] >= 0.35 for i, j in zip(anchors, matched)):
            continue
        added = next(box for index, box in enumerate(first) if index not in matched)
        confirmation = max((box.confidence for box in second if iou(box, added) >= 0.60), default=0)
        if min(added.confidence, confirmation) < cutoff or any(iou(old, added) >= 0.45 for old in boxes):
            continue
        evidence.append((min(added.confidence, confirmation), added))
    best = max(evidence, key=lambda pair: pair[0], default=None)
    return [*boxes, best[1]] if best is not None else boxes

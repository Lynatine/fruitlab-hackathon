"""Compare a single final cutoff with bounded per-class cutoffs on saved runs."""

import argparse
from pathlib import Path

from benchmarks.select_manual_threshold import load_profiles
from fruitlab.core import NAMES, sha256, write_json
from fruitlab.dataset import Frame
from fruitlab.metrics import operating_metrics


GRID = (0.35, 0.375, 0.40, 0.425, 0.45, 0.475, 0.50, 0.525)


def describe(frames, thresholds):
    filtered = [Frame(f.name, f.width, f.height, f.truth, tuple(
        box for box in f.predictions if box.confidence >= thresholds[box.category]
    )) for f in frames]
    return {**operating_metrics(filtered, 0.0), "images": len(frames),
            "exact_total": sum(len(f.truth) == len(f.predictions) for f in filtered)}


def evaluate(validation, public, baseline):
    selection = [operating_metrics(validation["clean"], t)["per_class"] for t in GRID]
    selected = [
        max(zip(GRID, selection), key=lambda x: (x[1][name]["f1"], -x[1][name]["count_mae"],
                                                -abs(x[0] - baseline), -x[0]))[0]
        for name in NAMES
    ]
    variants = {"shared": [baseline] * len(NAMES), "per_class": selected}
    return {
        "criterion": "class F1 on clean external validation with manual annotations, then class MAE, then distance to shared cutoff",
        "grid": GRID,
        "thresholds": {name: dict(zip(NAMES, t)) for name, t in variants.items()},
        "validation": {name: {profile: describe(frames, t) for profile, frames in validation.items()}
                       for name, t in variants.items()},
        "public": {name: {profile: describe(frames, t) for profile, frames in public.items()}
                   for name, t in variants.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(load_profiles(args.validation), load_profiles(args.public), args.baseline)
    result["validation_predictions_sha256"] = sha256(args.validation)
    result["public_predictions_sha256"] = sha256(args.public)
    write_json(args.output, result)


if __name__ == "__main__":
    main()

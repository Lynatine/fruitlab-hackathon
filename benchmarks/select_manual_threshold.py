"""Select a final confidence cutoff on clean validation with manual annotations; replay it unchanged."""

import argparse
import json
from pathlib import Path

from fruitlab.core import Box, sha256, write_json
from fruitlab.dataset import Frame
from fruitlab.metrics import operating_metrics


THRESHOLDS = (0.35, 0.375, 0.40, 0.425, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def load_profiles(path):
    profiles = {}
    for row in json.loads(path.read_bytes()):
        truth, predictions = (tuple(Box.from_dict(box) for box in row[key])
                              for key in ("truth", "prediction"))
        profiles.setdefault(row["profile"], []).append(Frame(row["file"], 0, 0, truth, predictions))
    return profiles


def scores(frames, cutoff):
    metrics = operating_metrics(frames, cutoff)
    metrics["images"] = len(frames)
    metrics["exact_total"] = sum(
        len(frame.truth) == sum(box.confidence >= cutoff for box in frame.predictions)
        for frame in frames
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", required=True)
    args = parser.parse_args()
    report = {"selection": "maximum clean validation macro-F1, then lower MAE, then lower confidence",
              "scope": "final confidence gate after the existing v6 NMS, hand mask and CLIP",
              "threshold_grid": THRESHOLDS, "variants": {}}
    for variant in args.variants:
        validation = args.runs / f"{variant}-evaluation/predictions.json"
        public = args.runs / f"{variant}-public/predictions.json"
        validation_profiles = load_profiles(validation)
        grid = [scores(validation_profiles["clean"], cutoff) for cutoff in THRESHOLDS]
        selected = max(grid, key=lambda row: (row["macro_f1"], -row["count_mae"], -row["confidence"]))
        cutoff = selected["confidence"]
        report["variants"][variant] = {
            "confidence": cutoff, "clean_validation_grid": grid,
            "validation_predictions_sha256": sha256(validation),
            "public_predictions_sha256": sha256(public),
            "validation": {name: scores(frames, cutoff) for name, frames in validation_profiles.items()},
            "public": {name: scores(frames, cutoff) for name, frames in load_profiles(public).items()},
        }
    write_json(args.output, report)


if __name__ == "__main__":
    main()

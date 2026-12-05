"""Compare rehearsal and ordinary on matching photos under fixed and selected cutoffs."""

import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path

import numpy as np

from benchmarks.select_manual_threshold import load_profiles, scores
from fruitlab.core import sha256, write_json


SEED = 20261205
TRIALS = 10000
FIXED = 0.35


def abs_count_errors(frames, cutoff):
    return np.array([abs(len(frame.truth) - sum(box.confidence >= cutoff for box in frame.predictions))
                     for frame in frames], dtype=np.float64)


def paired_comparison(ordinary, rehearsal, cutoffs, seed):
    if [(f.name, f.truth) for f in ordinary] != [(f.name, f.truth) for f in rehearsal]:
        raise ValueError("Both runs must use the same images and annotations in the same order.")
    ordinary_cutoff, rehearsal_cutoff = cutoffs
    differences = abs_count_errors(rehearsal, rehearsal_cutoff) - abs_count_errors(ordinary, ordinary_cutoff)
    sample_indexes = np.random.default_rng(seed).integers(0, len(differences), (TRIALS, len(differences)))
    lower, upper = np.quantile(differences[sample_indexes].mean(axis=1), [.025, .975])
    return {"ordinary": scores(ordinary, ordinary_cutoff), "rehearsal": scores(rehearsal, rehearsal_cutoff),
            "mae_rehearsal_minus_ordinary": float(differences.mean()),
            "mae_paired_photo_bootstrap_percentile_95": [float(lower), float(upper)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("ordinary-runs", "rehearsal-runs", "ordinary-thresholds", "rehearsal-thresholds", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    ordinary_threshold = json.loads(args.ordinary_thresholds.read_bytes())["variants"]["ordinary"]["confidence"]
    rehearsal_threshold = json.loads(args.rehearsal_thresholds.read_bytes())["variants"]["rehearsal"]["confidence"]
    report = {"scope": "public datasets only", "bootstrap_trials": TRIALS, "bootstrap_seed": SEED,
              "selected_cutoffs": {"ordinary": ordinary_threshold, "rehearsal": rehearsal_threshold}, "sets": {}}
    for name in ("evaluation", "public"):
        ordinary = args.ordinary_runs / f"ordinary-{name}/predictions.json"
        rehearsal = args.rehearsal_runs / f"rehearsal-{name}/predictions.json"
        ordinary_profiles, rehearsal_profiles = load_profiles(ordinary), load_profiles(rehearsal)
        if ordinary_profiles.keys() != rehearsal_profiles.keys():
            raise ValueError("The evaluation profiles differ between the paired runs.")
        group = {"ordinary_predictions_sha256": sha256(ordinary), "rehearsal_predictions_sha256": sha256(rehearsal)}
        for profile in ordinary_profiles:
            seed = SEED + int.from_bytes(digest(f"{name}/{profile}".encode()).digest()[:4])
            frames = ordinary_profiles[profile], rehearsal_profiles[profile]
            group[profile] = {
                "fixed_cutoff": paired_comparison(*frames, (FIXED, FIXED), seed),
                "validation_selected_cutoff": paired_comparison(*frames, (ordinary_threshold, rehearsal_threshold), seed),
            }
        report["sets"][name] = group
    write_json(args.output, report)


if __name__ == "__main__":
    main()

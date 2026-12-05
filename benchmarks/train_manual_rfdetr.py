"""Adapt the verified v6 detector to a prepared four-class training split."""

import argparse
from pathlib import Path

import torch
from rfdetr import RFDETRNano

from benchmarks.audit_fruit_v6 import WEIGHTS
from fruitlab.core import NAMES, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    args = parser.parse_args()
    initial = args.weights / "rf-detr-nano-clean.pth"
    expected = WEIGHTS[initial.name]
    if sha256(initial) != expected:
        parser.error("Expected the verified v6 detector.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new checkpoint directory.")
    if not all((args.dataset / split / "_annotations.coco.json").is_file() for split in ("train", "valid")):
        parser.error("Use a prepared COCO dataset with both train and valid annotations.")

    seed = 20261205
    lr = 0.00005
    config = {"data": args.dataset.name, "epochs": args.epochs, "batch_size": args.batch_size,
              "device": args.device, "seed": seed, "learning_rate": lr, "freeze_encoder": True,
              "image_resolution": 384, "use_ema": True, "starting_sha256": expected,
              "train_annotations_sha256": sha256(args.dataset / "train/_annotations.coco.json"),
              "validation_annotations_sha256": sha256(args.dataset / "valid/_annotations.coco.json")}
    write_json(args.output / "experiment-settings.json", config)
    print(config, flush=True)

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = RFDETRNano(pretrain_weights=initial.resolve(), num_classes=len(NAMES),
                       device=args.device, freeze_encoder=True)
    if tuple(model.class_names) != NAMES:
        raise ValueError(f"Unexpected class names: {model.class_names}")
    model.train(dataset_dir=args.dataset.resolve(), dataset_file="roboflow", output_dir=args.output.resolve(),
                epochs=args.epochs, batch_size=args.batch_size, eval_batch_size=args.batch_size,
                device=args.device, lr=lr, seed=seed, num_workers=0, multi_scale=False, use_ema=True,
                run_test=False, amp_dtype=None, progress_bar="tqdm", tensorboard=False, checkpoint_interval=1,
                notes={"initial_checkpoint_sha256": expected, "training_data": args.dataset.name})
    best = args.output / "checkpoint_best_total.pth"
    if not best.is_file():
        raise FileNotFoundError(best)
    write_json(args.output / "checkpoint.json", {"sha256": sha256(best), "file": best.name, **config})
    print(f"{best} SHA-256 {sha256(best)}", flush=True)


if __name__ == "__main__":
    main()

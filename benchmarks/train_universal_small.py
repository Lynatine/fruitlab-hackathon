"""Fit the official COCO RF-DETR Small on the screened rehearsal dataset."""

import argparse
from pathlib import Path

import torch
from rfdetr import RFDETRSmall

from fruitlab.core import NAMES, sha256, write_json


START_SHA256 = "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("initial", "dataset", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    parser.add_argument("--epochs", default=5, type=int)
    parser.add_argument("--batch-size", default=4, type=int)
    args = parser.parse_args()
    initial = args.initial.resolve()
    if sha256(initial) != START_SHA256:
        parser.error("Expected the hash-verified official RF-DETR Small COCO weights.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new checkpoint directory.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("The MPS device is unavailable.")

    seed = 20261205
    lr = 0.00015
    resolution = 512
    settings = {
        "data": "ordinary_and_v6_train_rehearsal",
        "architecture": "RF-DETR Small, native 512",
        "starting_weights": "COCO",
        "starting_sha256": START_SHA256,
        "image_resolution": resolution,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": lr,
        "device": args.device,
        "seed": seed,
        "freeze_encoder": True,
        "use_ema": True,
        "train_annotations_sha256": sha256(args.dataset / "train/_annotations.coco.json"),
        "validation_annotations_sha256": sha256(args.dataset / "valid/_annotations.coco.json"),
    }
    write_json(args.output / "experiment-settings.json", settings)
    print(settings, flush=True)

    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = RFDETRSmall(pretrain_weights=initial, num_classes=len(NAMES),
                       resolution=resolution, device=args.device, freeze_encoder=True,
                       trust_checkpoint=True)
    model.train(dataset_dir=args.dataset.resolve(), dataset_file="roboflow", output_dir=args.output.resolve(),
                epochs=args.epochs, batch_size=args.batch_size, eval_batch_size=args.batch_size,
                device=args.device, lr=lr, seed=seed, num_workers=0, multi_scale=False, use_ema=True,
                run_test=False, amp_dtype=None, progress_bar="tqdm", tensorboard=False,
                checkpoint_interval=args.epochs, notes={"initial_checkpoint_sha256": START_SHA256})
    best = args.output / "checkpoint_best_total.pth"
    if not best.is_file():
        raise FileNotFoundError(best)
    write_json(args.output / "checkpoint.json", {"file": best.name, "sha256": sha256(best), **settings})
    print(f"{best} SHA-256 {sha256(best)}", flush=True)


if __name__ == "__main__":
    main()

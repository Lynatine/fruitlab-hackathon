# RF-DETR Small on the mixed split

Small started from COCO weights with a new four-class head. We froze the encoder and trained on the same [364 images](universal-rehearsal.md) for five epochs at 512 px with batch size 4, learning rate 0.00015, EMA and seed 20261205 on Apple MPS. Nano used different initial weights, resolution and training settings.

## Results

Each cell gives total-count MAE / Macro F1 at validation-selected class thresholds. Small used 0.35 for apples, 0.40 for bananas, 0.525 for pears and 0.35 for oranges. The [release](../configs/release.json) uses Nano for bananas with its own threshold of 0.425.

| Set | Nano Ordinary | Nano mixed | Small mixed |
| --- | ---: | ---: | ---: |
| Validation (80) | 1.138 / 76.11% | 1.025 / 78.92% | **0.875 / 82.66%** |
| Low light (80) | 1.213 / 74.04% | 1.175 / 75.69% | **1.063 / 79.77%** |
| Blur + noise (80) | 1.238 / 71.65% | 1.063 / 77.12% | **0.925 / 78.86%** |
| Public (163) | **0.380 / 80.45%** | 0.442 / 78.04% | 0.417 / 78.23% |

Small and Nano Ordinary both reached 0.443 total-count MAE on the 88 Open Images and Objects365 photos. On the other 75 v6 photos, Small scored 0.387 and Nano Ordinary scored 0.307. The best Small EMA checkpoint reached 0.6559 validation mAP@50–95 in the trainer. The production pipeline applies additional filters.

[Comparison by source](universal-candidates.json) · [Thresholds](universal-class-thresholds-small.json) · [Checkpoint](universal-training/small/checkpoint.json) · [Training log](universal-training/small/training.log) · [Epoch metrics](universal-training/small/metrics.csv)

## Experiment commands

Use the [mixed dataset](universal-rehearsal.md#experiment-commands) and save the [original Small COCO weights](https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth) as `.fruitlab/pretrained/v6/rf-detr-small-coco.pth`. The trainer verifies the starting SHA-256. These initial training weights are separate from the fine-tuned release archive.

```bash
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
root=runs/universal-small-reproduce
data=runs/universal-reproduce/dataset
weights=.fruitlab/pretrained/v6
public=dataset/public163
checkpoint="$root/small/checkpoint_best_total.pth"

.venv/bin/python -m benchmarks.train_universal_small --initial "$weights/rf-detr-small-coco.pth" \
  --dataset "$data" --output "$root/small" --device mps --epochs 5 --batch-size 4
.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --checkpoint "$checkpoint" --val-coco-directory "$data/valid" --output "$root/small-evaluation"
.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --checkpoint "$checkpoint" --public-dataset "$public" --profile clean --output "$root/small-public"
.venv/bin/python -m benchmarks.select_manual_threshold \
  --runs "$root" --variants small --output "$root/threshold-selection.json"
.venv/bin/python -m benchmarks.calibrate_fruit_class_thresholds \
  --validation "$root/small-evaluation/predictions.json" \
  --public "$root/small-public/predictions.json" --baseline 0.35 \
  --output "$root/class-thresholds.json"
```

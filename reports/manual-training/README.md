# RF-DETR Nano on team annotations

[Full evaluation](../../docs/REPORT.md) · [Mixed-data experiment](../universal-rehearsal.md)

We fine-tuned the Nano v6 checkpoint twice with the DINOv2 encoder frozen. Both runs used Apple MPS, three epochs, batch size 8, 384 px inputs, a learning rate of 0.00005 and seed 20261205. The trainer selected an exponential moving average checkpoint using validation mAP@50–95.

The team manually annotated photos from external sources. After removing two exact duplicates and two matches to the public benchmark, 193 training images and 80 validation images remained. The Mild variant changed the pixels of 57 training photos (30 blurred, 14 darkened, 13 noisy). Both variants used the same labels and identical validation images. [Dataset audit](../manual-data-audit.json) · [Source checks](../manual-provenance-crosscheck.json)

## Fixed threshold comparison

All runs used confidence 0.35, NMS at 0.70, hand verification and CLIP with a 0.03 margin. AP uses final predictions. Low light uses gamma 1.65 and brightness 0.80. Blur uses a 5 px motion kernel and Gaussian noise with a standard deviation of 8 on the 0–255 scale. Both stress tests reuse the 80 validation scenes.

| Set | Detector | Total-count MAE ↓ | Macro F1 ↑ | mAP@50 | mAP@50–95 | Exact total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Validation (80) | v6 | 1.350 | 69.11% | 0.574 | 0.412 | 45/80 |
| Validation (80) | Ordinary | 1.325 | 73.63% | 0.702 | 0.526 | 42/80 |
| Validation (80) | Mild | 1.288 | 73.92% | 0.705 | 0.528 | 43/80 |
| Low light (80) | v6 | 1.425 | 65.95% | 0.539 | 0.390 | 44/80 |
| Low light (80) | Ordinary | 1.300 | 72.69% | 0.688 | 0.512 | 44/80 |
| Low light (80) | Mild | 1.263 | 72.01% | 0.678 | 0.507 | 47/80 |
| Blur + noise (80) | v6 | 1.400 | 63.77% | 0.515 | 0.369 | 43/80 |
| Blur + noise (80) | Ordinary | 1.363 | 70.01% | 0.663 | 0.503 | 45/80 |
| Blur + noise (80) | Mild | 1.400 | 70.05% | 0.658 | 0.495 | 45/80 |
| Public (163) | v6 | 0.393 | 76.11% | 0.717 | 0.567 | 130/163 |
| Public (163) | Ordinary | 0.497 | 77.52% | 0.779 | 0.613 | 126/163 |
| Public (163) | Mild | 0.509 | 75.96% | 0.767 | 0.610 | 125/163 |

Mild had the lowest validation error on clean and darkened images. The starting checkpoint counted best on the public set. At this threshold, both adaptations found 31 true pears there, up from 22, but false pear detections increased from 6 to 27 and 30 respectively. We then selected thresholds using clean validation Macro F1. [Threshold search](../manual-threshold-selection.json)

| Run | Validation | Public | Training |
| --- | --- | --- | --- |
| Starting checkpoint | [80](v6-evaluation.json) | [163](v6-public.json) | [v6](https://www.kaggle.com/code/sigmaborov/fruit-clean-rfdetr-nano-vs-grounding-dino) |
| Ordinary | [80](ordinary/evaluation.json) | [163](ordinary/public.json) | [Settings](ordinary/experiment-settings.json) · [Epochs](ordinary/metrics.csv) |
| Mild | [80](augmented_mild/evaluation.json) | [163](augmented_mild/public.json) | [Settings](augmented_mild/experiment-settings.json) · [Epochs](augmented_mild/metrics.csv) |

## Experiment commands

These commands document the original experiment. They require the three external data archives named below, the [public dataset](../../benchmarks/prepare_common_fruit_test.py) with images and labels at `dataset/public163`, and the [release installation](../../README.md#quick-start). The archives are not included. The CSV archive is used for a data comparison only.

Run from the repository root with Python 3.12 and the additional training packages `rfdetr[train]==1.13.0`, `opencv-python==5.1.0.95` and `PyYAML`. The recorded runs used MPS. The trainer also accepts `--device cpu`.

```bash
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
public=dataset/public163
root=runs/manual-reproduce
weights=.fruitlab/pretrained/v6

.venv/bin/python -m benchmarks.prepare_manual_experiment \
  --ordinary "$HOME/Downloads/ordinary.zip" \
  --mild "$HOME/Downloads/augmented_mild.zip" \
  --csv "$HOME/Downloads/fruits_yolo_csv.zip" \
  --public-images "$public/images" \
  --output "$root/datasets" --report "$root/data-audit.json"

.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --val-coco-directory "$root/datasets/ordinary/valid" --output "$root/v6-evaluation"
.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --public-dataset "$public" --profile clean --output "$root/v6-public"

for candidate in ordinary augmented_mild; do
  .venv/bin/python -m benchmarks.train_manual_rfdetr --weights "$weights" \
    --dataset "$root/datasets/$candidate" --output "$root/$candidate" \
    --epochs 3 --batch-size 8 --device mps
  checkpoint="$root/$candidate/checkpoint_best_total.pth"
  .venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
    --checkpoint "$checkpoint" --val-coco-directory "$root/datasets/ordinary/valid" \
    --output "$root/$candidate-evaluation"
  .venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
    --checkpoint "$checkpoint" --public-dataset "$public" --profile clean \
    --output "$root/$candidate-public"
done

.venv/bin/python -m benchmarks.select_manual_threshold --runs "$root" --variants ordinary augmented_mild --output "$root/threshold-selection.json"
```

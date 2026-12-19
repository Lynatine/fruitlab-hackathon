# Mixing team annotations with v6 training data

We tested whether including examples from the original training distribution improved generalization. After removing a resized background duplicate from the 193-image [Ordinary split](manual-training/README.md), we combined 192 team-annotated external images and 172 v6 training images. The 364 images included 66 background scenes.

The audit searched for exact duplicates and perceptual hashes within Hamming distance 6, including mirrored copies. It compared training images against the 80 validation photos, the 163 public images and decodable v6 validation and test images. One animated v6 validation file could not be checked and stayed out of training. [Audit and hashes](universal-data-audit.json)

The upstream v6 archive lists [Fruit Images for Object Detection](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection), [Pear640](https://doi.org/10.17770/etr2023vol1.7293) and [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html).

## RF-DETR Nano

Both runs started from the same v6 weights with a frozen encoder, 384 px inputs, three epochs, batch 8, learning rate 0.00005, EMA and seed 20261205. Each cell gives total-count MAE / Macro F1. Class thresholds were chosen on the 80 clean validation images.

| Set | Ordinary, 0.35 | Mixed, 0.35 | Ordinary, class thresholds | Mixed, class thresholds |
| --- | ---: | ---: | ---: | ---: |
| Validation (80) | 1.325 / 73.63% | 1.125 / 75.84% | 1.138 / 76.11% | **1.025 / 78.92%** |
| Low light (80) | 1.300 / 72.69% | 1.150 / 75.55% | 1.213 / 74.04% | **1.175 / 75.69%** |
| Blur + noise (80) | 1.363 / 70.01% | 1.225 / 74.55% | 1.238 / 71.65% | **1.063 / 77.12%** |
| Public (163) | 0.497 / 77.52% | 0.521 / 75.98% | **0.380 / 80.45%** | 0.442 / 78.04% |

Mixed training improved validation scores. Ordinary with class thresholds was stronger on the public set. With a single tuned threshold per model (0.425 and 0.450), public MAE was 0.436 and 0.423. The paired 95% bootstrap interval for the difference crossed zero (−0.074 to +0.055, 10,000 resamples). The release uses Ordinary for bananas.

[Checkpoint](universal-training/checkpoint.json) · [Training log](universal-training/training.log) · [Epoch metrics](universal-training/metrics.csv) · [Paired comparison](universal-comparison.json) · [Class thresholds](universal-class-thresholds-rehearsal.json)

## Experiment commands

Run after the [manual experiment](manual-training/README.md#experiment-commands). This also requires the external Fruit Hackathon v6 archive with its original directory structure.

```bash
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
root=runs/universal-reproduce
weights=.fruitlab/pretrained/v6
public=dataset/public163
source="$root/fruit_clean_v1.zip"
mkdir -p "$root"
unzip -p "$HOME/Downloads/Fruit-Hackathon-v6.zip" Fruit-Hackathon-v6/data/fruit_clean_v1.zip > "$source"

.venv/bin/python -m benchmarks.prepare_universal_experiment \
  --manual runs/manual-reproduce/datasets/ordinary --v6 "$source" \
  --public-images "$public/images" --output "$root/dataset" --report "$root/data-audit.json"
.venv/bin/python -m benchmarks.train_manual_rfdetr --weights "$weights" \
  --dataset "$root/dataset" --output "$root/rehearsal" --device mps --epochs 3 --batch-size 8
checkpoint="$root/rehearsal/checkpoint_best_total.pth"
.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --checkpoint "$checkpoint" --val-coco-directory "$root/dataset/valid" --output "$root/rehearsal-evaluation"
.venv/bin/python -m benchmarks.evaluate_manual_experiment --weights "$weights" \
  --checkpoint "$checkpoint" --public-dataset "$public" --profile clean --output "$root/rehearsal-public"
.venv/bin/python -m benchmarks.select_manual_threshold \
  --runs "$root" --variants rehearsal --output "$root/threshold-selection.json"
.venv/bin/python -m benchmarks.calibrate_fruit_class_thresholds \
  --validation "$root/rehearsal-evaluation/predictions.json" \
  --public "$root/rehearsal-public/predictions.json" --baseline 0.45 \
  --output "$root/class-thresholds.json"
.venv/bin/python -m benchmarks.compare_universal_experiment --ordinary-runs runs/manual-reproduce \
  --rehearsal-runs "$root" --ordinary-thresholds runs/manual-reproduce/threshold-selection.json \
  --rehearsal-thresholds "$root/threshold-selection.json" --output "$root/comparison.json"
```

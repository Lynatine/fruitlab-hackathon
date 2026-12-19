# How FruitLab counts fruit

[Project overview](../README.md) · [Run the example](OWN_DATA.md) · [Release settings](../configs/release.json)

## Organizer evaluation

We ran [hackathon-v1](https://github.com/Lynatine/fruitlab-hackathon/tree/hackathon-v1) on the organizers’ 367 images and scored its predictions against 626 annotated objects. The release processed 366 images. We assigned an empty prediction to one multi-frame JPEG and retained it in the denominator.

| Fruit | Count MAE ↓ | Precision | Recall | F1 | Matched | Extra | Missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple | 0.193 | 72.87% | 86.16% | 78.96% | 137 | 51 | 22 |
| Banana | 0.057 | 94.05% | 92.40% | 93.22% | 158 | 10 | 13 |
| Pear | 0.243 | 70.66% | 70.24% | 70.45% | 118 | 49 | 50 |
| Orange | 0.112 | 89.52% | 73.44% | 80.69% | 94 | 11 | 34 |

Bananas had the highest F1. Pears were the hardest class, with 49 false positives and 50 misses. Those errors nearly cancel in the aggregate, which is why we measure them on each photo.

### Two ways to measure counting error

If the model calls a pear an apple, the total is still correct. The apple count is off by one and the pear count is off by one.

- **MAE per image and class** averages the absolute difference for each fruit on each photo. The release accumulated 222 errors across 367 × 4 counts, giving **0.151**. The report field is `count_mae_per_image_and_class`.
- **Total-count MAE** compares the number of fruits in each photo regardless of class. There were 132 errors across 367 photos, giving **0.360**. The report field is `count_mae`. The total matched exactly on **284/367** photos.

[Detection scoring](../fruitlab/metrics.py) matches predictions to same-class annotations in descending confidence order, once per annotation at IoU ≥ 0.50. Macro F1 gives each class equal weight. COCO AP uses the final boxes after all filters. The batch tool also reports AP for the raw ranked detections separately.

### Overlap and robustness

The organizer set contained 287 originals and 80 modified inputs. Related images can occur more than once. We identified six images related to the training set and another 37 related to earlier evaluation sets. These counts include derivatives. The audit can miss other near-duplicates.

| Subset | Photos | MAE per class ↓ | Total-count MAE ↓ | Macro F1 ↑ | mAP@50 ↑ | mAP@50–95 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full organizer set | 367 | 0.151 | 0.360 | 80.83% | 74.76% | 57.11% |
| Excluding known training overlap | 361 | 0.154 | 0.366 | 80.50% | 74.25% | 56.69% |
| Excluding both groups | 324 | 0.159 | 0.389 | 79.08% | 72.47% | 54.93% |

All organizer images contained at least one target fruit. This set cannot tell us how often the model fires on an empty scene. Median inference time was **186 ms** on the 366 decoded images on an ARM64 Mac with 10 logical CPUs. This timing excludes model loading and image decoding.

[Organizer metrics, source counts, input hashes and overlap groups](../reports/hackathon-v1-organizer367.json) · [Original results entry in Russian](https://github.com/Lynatine/fruitlab-hackathon/blob/e01bc377d3d7f895a5b36b308b129c9440d1e265/README.md)

## Model selection

We used 80 team-annotated validation images for checkpoint and threshold selection. A separate set of 163 public images helped us compare complete pipelines. It combines 88 images from [Open Images](https://storage.googleapis.com/openimages/web/index.html) and [Objects365](https://www.objects365.org/) with 75 from the [v6 benchmark](https://www.kaggle.com/datasets/sigmaborov/fruit-hackathon-clean-benchmark) after exact deduplication. Both sets informed development.

| Pipeline | Total-count MAE, 80 ↓ | Macro F1, 80 ↑ | Total-count MAE, 163 ↓ | Macro F1, 163 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Nano v6 + CLIP baseline | 1.350 | 69.11% | 0.393 | 76.11% |
| Fine-tuned Nano, class thresholds | 1.138 | 76.11% | 0.380 | 80.45% |
| Fine-tuned Small, class thresholds | **0.875** | **82.66%** | 0.417 | 78.23% |
| Small + Nano, full release | 0.900 | 81.47% | **0.368** | **81.44%** |

Small performed best on the 80 photos. On the public set, banana F1 fell to **70.42%** with Small compared with **83.78%** with Nano. Keeping Nano for bananas gave us a better result on the public set at a small cost on the 80 photos. The configurations differ in their training data, input resolution and postprocessing. This comparison measures the complete systems.

[Candidate breakdown](../reports/universal-candidates.json) · [Baseline validation](../reports/manual-training/v6-evaluation.json) · [Baseline public results](../reports/public-v6-clip-163.json) · [Release on 80](../reports/hackathon-v1-team80.json) · [Release on 163](../reports/hackathon-v1-public163.json)

## Inference decisions

1. **Exposure.** On a 96 × 96 grayscale preview, both median luminance and the 90th percentile must fall below 0.26 and 0.69 respectively. [Gamma correction](../fruitlab/exposure.py) then applies an exponent of 0.74 to the working copy.
2. **Proposals.** Each [detector](../benchmarks/audit_fruit_v6.py) starts at confidence 0.35 and applies class-agnostic non-maximum suppression at IoU 0.70. If two differently classified boxes overlap heavily and only one scores at least 0.65, the system checks for a hand. When a hand covers enough of the suspect region, it masks the hand and reruns the detector. It drops the weak box only if it disappears while the stronger one survives.
3. **Citrus.** [CLIP ViT-B/32](../benchmarks/orange_clip_verifier.py) sees each orange crop with 12% padding on each side. The crop is rejected if the strongest alternative beats a whole orange by more than 0.03 in cosine similarity. In an [88-image pilot with the earlier v6 model](../reports/clip-orange-pilot.json), this reduced false orange boxes from 30 to 9 at the same 35 true positives. A zero margin left only 10 true positives.
4. **Merge.** [FruitPipeline](../fruitlab/web.py) selects Small for apples, pears and oranges and Nano for bananas. It applies the [class thresholds](../configs/release.json) and repeats suppression across detectors.
5. **Bunches.** [Banana recovery](../fruitlab/banana_refine.py) compares crops at 384 and 512 pixels. Existing boxes must still match. Both passes must support the new box, which must also be distinct from previous detections. This added two correct bananas and no false positives on the 80 clean photos. The one-box cap still allows undercounts in dense bunches. [Paired results](../reports/banana-robustness.json)

## Training data

The team annotated external images in YOLO format. We removed two duplicate files and two matches to Open Images from 197 training photos. The 80-image validation split includes 13 background images. We kept it separate from weight updates.

| Release component | Starting weights | Training images | Input | Epochs | Batch | Learning rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [RF-DETR Nano](../reports/manual-training/README.md) | [Fruit Hackathon v6](https://www.kaggle.com/code/sigmaborov/fruit-clean-rfdetr-nano-vs-grounding-dino) | 193 | 384 | 3 | 8 | 0.00005 |
| [RF-DETR Small](../reports/universal-small.md) | COCO | 364 | 512 | 5 | 4 | 0.00015 |

For Small we removed one additional resized duplicate, then combined 192 team-annotated images with 172 v6 training images. Both training runs froze the encoder and used exponential moving averages. The release archive contains the inference weights. The full training and evaluation datasets are external and are not bundled.

[Annotation audit](../reports/manual-data-audit.json) · [Source checks](../reports/manual-provenance-crosscheck.json) · [Mixed dataset](../reports/universal-rehearsal.md) · [Checkpoint packaging](../reports/checkpoint-packaging.json)

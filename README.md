# FruitLab

**AtomAI Hack 2026 · Second-degree prize (призёр II степени)**

FruitLab counts apples, bananas, pears and oranges in a photo. Every fruit in the total has a bounding box and a confidence score, so you can check what the model counted. The app runs locally on CPU and saves results to SQLite for review or export to CSV and JSON.

**284 of 367 photos** had the correct total count on the organizer dataset. The model achieved **80.83% Macro F1** for detection and **0.151 mean absolute error per class per photo** for counting.

[Quick start](#quick-start) · [Evaluation](docs/REPORT.md) · [Model weights](https://github.com/Lynatine/fruitlab-hackathon/releases/tag/hackathon-v1) · [Русская версия](docs/README.ru.md)

![FruitLab draws one banana box and two orange boxes. A lemon next to the oranges remains unmarked.](docs/assets/fruitlab-demo.jpg)

*Try the [sample photo](examples/images/trolley.jpg). The lemon stays out of the count. [Photo credit and labels](examples/README.md).*

## Quick start

Use Python 3.12, Git and a POSIX shell. The installer downloads an 819 MB archive from the GitHub release and verifies its SHA-256 checksum and all five weight files.

```sh
git clone https://github.com/Lynatine/fruitlab-hackathon.git
cd fruitlab-hackathon
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-web.txt
.venv/bin/python scripts/install_weights.py
./run-web.sh
```

Open [localhost:8765](http://127.0.0.1:8765/) and upload `examples/images/trolley.jpg`. The first request loads the models. The interface is in Russian. Choose **Сохранить** to save a result and **История** to review or export it.

For a folder of photos, run the same pipeline from the command line.

```sh
.venv/bin/python -m fruitlab.release_batch examples/images --output runs/demo
```

Open `runs/demo/predictions.json` for counts and boxes. Each run needs a fresh output directory. [Labeled evaluation, tests and troubleshooting](docs/OWN_DATA.md)

## Why two detectors?

A model that counted well on our validation photos made more mistakes on another set. We compared the errors by class and kept **RF-DETR Small** for apples, pears and oranges and **RF-DETR Nano** for bananas. On 163 public images, the combined pipeline made an average total-count error of **0.368** fruit per image, compared with **0.380** for Nano and **0.417** for Small. [Experiment details](docs/REPORT.md#model-selection)

Three recurring errors shaped the rest of the [pipeline](fruitlab/web.py).

- **Lemons counted as oranges.** [CLIP](benchmarks/orange_clip_verifier.py) checks orange candidates against alternative descriptions. On an earlier 88-image experiment, false orange detections fell from 30 to 9 while all 35 correct detections survived.
- **Bananas hidden in bunches.** [Two crop sizes](fruitlab/banana_refine.py) must agree before the system adds a missed banana. It can recover at most one per photo.
- **Dark scenes.** [Exposure correction](fruitlab/exposure.py) brightens only underexposed inputs. The app displays the original photo so the result remains easy to inspect.

## Results

We evaluated the [frozen release](https://github.com/Lynatine/fruitlab-hackathon/tree/hackathon-v1) against the organizers’ annotations. Precision and recall use an IoU threshold of 0.50. The table reports AP for the boxes returned by the app.

| Organizer images | Count MAE per class ↓ | Macro F1 ↑ | mAP@50 ↑ | mAP@50–95 ↑ |
| --- | ---: | ---: | ---: | ---: |
| All 367 | 0.151 | 80.83% | 74.76% | 57.11% |
| 324 without known overlap | 0.159 | 79.08% | 72.47% | 54.93% |

We found six images related to training data and 37 related to earlier evaluation sets. The second row excludes both groups. One multi-frame file was scored with zero predictions. [Per-class results and limitations](docs/REPORT.md#organizer-evaluation) · [Run metrics](reports/hackathon-v1-organizer367.json)

## Team and credits

We built FruitLab as a two-person team. [@Lynatine](https://github.com/Lynatine) compared detectors, fine-tuned the models and built the web app and batch evaluation workflow. Ivan prepared the datasets and manually annotated the four fruit classes on photographs from external sources.

We fine-tuned [Nano](reports/manual-training/README.md) from the [Fruit Hackathon v6](https://www.kaggle.com/code/sigmaborov/fruit-clean-rfdetr-nano-vs-grounding-dino) checkpoint and [Small](reports/universal-small.md) from COCO weights. The project uses [RF-DETR](https://github.com/roboflow/rf-detr), [OpenAI CLIP](https://github.com/openai/CLIP) and [hand segmentation](https://github.com/guglielmocamporese/hands-segmentation-pytorch). [Data sources and training logs](docs/REPORT.md#training-data)

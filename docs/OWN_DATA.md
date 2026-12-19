# Running FruitLab on your photos

[Quick start](../README.md#quick-start) · [Example image and labels](../examples/README.md) · [Metric definitions](REPORT.md#two-ways-to-measure-counting-error)

Run these commands from the repository root after installing the web dependencies. Use single-frame JPEG or PNG files up to 65 megapixels. The browser accepts files up to 25 MiB. Coordinates refer to the image after EXIF orientation.

## Check the installation

```sh
.venv/bin/python scripts/install_weights.py --check
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m fruitlab.release_batch examples/images \
  --labels examples/labels --output runs/trolley
```

The tests use small fixtures and run without weights. The last command exercises the actual models. In `runs/trolley/predictions.json`, look for `"total": 3` and counts of 0 apples, 1 banana, 0 pears and 2 oranges. The sample checks the installation. Use a larger dataset containing all four classes to interpret Macro F1.

If you installed from a source ZIP or a fork, the installer may have no release to discover. Download [the archive](https://github.com/Lynatine/fruitlab-hackathon/releases/download/hackathon-v1/fruitlab-release-weights.tar.gz) and pass its local path to `.venv/bin/python scripts/install_weights.py`. The installer verifies the same hashes.

## Web app

Run `./run-web.sh` and open [the local app](http://127.0.0.1:8765/). For a separate instance, use `./run-web.sh --port 8766 --database .fruitlab/web/demo.sqlite3`.

The default database is `.fruitlab/web/fruitlab.sqlite3`. It stores a JPEG preview and detections even before you choose Save. When a new analysis is created, the app removes unsaved entries older than 24 hours. Saved entries persist across restarts. CSV includes one row per box and a row with blank box fields for images without detections.

## Batch inference and labels

```sh
.venv/bin/python -m fruitlab.release_batch path/to/images --output runs/photos
.venv/bin/python -m fruitlab.release_batch path/to/images \
  --labels path/to/labels --output runs/evaluation
```

Each output directory must be free of previous run files. Invalid input stops the batch. With `--labels`, each image needs a matching YOLO text file, including an empty file for a confirmed background. For example, `images/kitchen/01.jpg` maps to `labels/kitchen/01.txt`. A row is `class_id center_x center_y width height`, with coordinates normalized to image dimensions. IDs are 0 apple, 1 banana, 2 pear and 3 orange.

| Output | Contents |
| --- | --- |
| `predictions.json` | Per-image counts, boxes, confidence, elapsed time and optional reference counts |
| `images.coco.json` | Image IDs, filenames, hashes and one-based COCO categories |
| `predictions.coco.json` | Final detections in COCO bounding-box format |
| `ranked.coco.json` | Ranked detections before suppression and verification |
| `run.json` | Configuration, timing, hashes and metrics when labels are present |

## Optional training dataset audit

The original training workflow also supports a stricter [scene-level audit](../fruitlab/dataset.py). These minimums apply only to that workflow. You can run batch evaluation on any number of labeled photos.

| Split | Minimum photos | Minimum background photos | Minimum instances per class |
| --- | ---: | ---: | ---: |
| Train | 150 | 30 | 40 |
| Validation | 50 | 10 | 15 |
| Combined | 200, including 160 positive | 40 | 60 |

Use `dataset/own/images/train/kitchen-a/01.jpg` and `dataset/own/labels/train/kitchen-a/01.txt`, with separate scene folders under `val`. The audit checks labels, duplicate decoded images and scene IDs shared between splits. The converter writes COCO annotations for RF-DETR.

```sh
.venv/bin/python -m fruitlab check-data --dataset dataset/own
.venv/bin/python -m benchmarks.prepare_own_rfdetr --dataset dataset/own --output runs/own-coco
```

See the [training notes](../reports/manual-training/README.md) for additional dependencies and fine-tuning commands.

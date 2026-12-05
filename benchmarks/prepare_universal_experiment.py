"""Prepare previous-domain rehearsal on the manually annotated dataset and the original v6 training split."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256 as digest
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from shutil import copytree
from zipfile import ZipFile

from PIL import ImageOps

from benchmarks.prepare_hbt_v6 import signature
from benchmarks.prepare_manual_experiment import PHASH_DISTANCE, Photo, decode, find_near, public_photos
from fruitlab.core import NAMES, sha256, write_json


V6_DATA_SHA256 = "a01cd57efd90a97a79774ece7c1049be891d322e2aeaf1f3cc174557e410fa7e"


def identify(source, split, read_image, manifest, *, exclusions=None):
    class_map = {row["id"]: NAMES.index(row["name"]) + 1 for row in manifest["categories"]}
    if set(class_map.values()) != set(range(1, len(NAMES) + 1)):
        raise ValueError(f"{source} must contain the same four classes.")
    boxes = defaultdict(list)
    for row in manifest["annotations"]:
        boxes[row["image_id"]].append({**row, "category_id": class_map[row["category_id"]]})
    for record in manifest["images"]:
        filename = record["file_name"]
        if PurePosixPath(filename).parts != (filename,):
            raise ValueError(f"Unexpected image path: {filename}")
        encoded = read_image(filename)
        name = f"{source}/{split}/{filename}"
        try:
            image, fmt, date = decode(encoded)
        except (ValueError, OSError) as exc:
            if exclusions is None:
                raise
            exclusions.append({"file": name, "reason": str(exc)})
            continue
        expected = record["width"], record["height"]
        if image.size != expected:
            raise ValueError(f"Decoded geometry {image.size} differs from labels {expected} for {name}.")
        photo = Photo(split, name, encoded, b"", image.size, fmt, digest(encoded).hexdigest(),
                      signature(image), signature(ImageOps.mirror(image)), date, source, "")
        yield photo, boxes[record["id"]]


def local_split(path, split):
    root = path / split
    annotations = json.loads((root / "_annotations.coco.json").read_bytes())
    return list(identify("manual", split, lambda name: (root / name).read_bytes(), annotations))


def archive_split(archive, split, exclusions=None):
    with ZipFile(archive) as source:
        annotations = json.loads(source.read(f"{split}/_annotations.coco.json"))
        return list(identify("v6", split, lambda name: source.read(f"{split}/{name}"),
                             annotations, exclusions=exclusions))


def write_train(destination, data):
    destination.mkdir(parents=True)
    rows, targets = [], []
    counts = defaultdict(Counter)
    sources = []
    for photo, boxes in data:
        basename = f"{photo.source}-{PurePosixPath(photo.name).name}"
        pixels = photo.pixels
        if photo.format == "WEBP":
            basename = Path(basename).stem + ".png"
            image, _, _ = decode(pixels)
            stream = BytesIO()
            image.save(stream, format="PNG")
            pixels = stream.getvalue()
        (destination / basename).write_bytes(pixels)
        width, height = photo.size
        image_id = len(rows) + 1
        rows.append({"id": image_id, "file_name": basename, "width": width, "height": height})
        for box in boxes:
            targets.append({**box, "id": len(targets) + 1, "image_id": image_id})
            counts[photo.source][NAMES[box["category_id"] - 1]] += 1
        counts[photo.source].update(("images", "positive" if boxes else "background"))
        sources.append({"source": photo.name, "file_name": basename, "source_sha256": photo.checksum,
                        "encoded_sha256": digest(pixels).hexdigest(), "boxes": len(boxes)})
    write_json(destination / "_annotations.coco.json", {
        "images": rows, "annotations": targets,
        "categories": [{"id": i, "name": label, "supercategory": "fruit"} for i, label in enumerate(NAMES, 1)],
    })
    return dict(counts), sources


def prepare(args):
    if sha256(args.v6) != V6_DATA_SHA256:
        raise ValueError("Expected the verified v6 training-data archive.")
    manual_train = local_split(args.manual, "train")
    manual_val = local_split(args.manual, "valid")
    public = public_photos(args.public_images)
    if (len(manual_train), len(manual_val), len(public)) != (193, 80, 163):
        raise ValueError("Expected the prepared 193/80 manually annotated split and the 163-frame public benchmark.")
    exclusions = []
    v6_train = archive_split(args.v6, "train")
    v6_other = [item for split in ("valid", "test")
                     for item in archive_split(args.v6, split, exclusions)]
    held_out = [photo for photo, _ in manual_val] + public + [photo for photo, _ in v6_other]
    included = []
    for photo, boxes in [*manual_train, *v6_train]:
        if photo.name == "manual/train/background_013.jpg":
            exclusions.append({"file": photo.name, "match": "manual/train/background_029.jpg",
                               "reason": "verified_resized_wikimedia_duplicate"})
            continue
        match = find_near(photo, held_out)
        if match:
            exclusions.append({**match, "reason": "train_near_holdout"})
            continue
        match = find_near(photo, [kept for kept, _ in included])
        if match:
            exclusions.append({**match, "reason": "train_near_existing_train"})
            continue
        included.append((photo, boxes))
    counts, sources = write_train(args.output / "train", included)
    copytree(args.manual / "valid", args.output / "valid")
    report = {
        "v6_archive_sha256": V6_DATA_SHA256,
        "manual_input_training_images": len(manual_train),
        "v6_input_training_images": len(v6_train),
        "validation_images": len(manual_val),
        "public_images_screened": len(public),
        "v6_validation_and_test_images_screened": len(v6_other),
        "phash_distance": PHASH_DISTANCE,
        "train_source_counts": counts,
        "exclusions": exclusions,
        "train_manifest": sources,
        "validation_annotations_sha256": sha256(args.output / "valid/_annotations.coco.json"),
        "own_photos_attested": False,
    }
    write_json(args.report, report)
    print({"train": counts, "validation": len(manual_val), "exclusions": len(exclusions)}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("manual", "v6", "public-images", "output", "report"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()

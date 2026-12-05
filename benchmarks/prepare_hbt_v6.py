"""Convert the pinned HBT train and validation splits to four-class COCO."""

import argparse
from collections import Counter
from hashlib import sha256 as digest
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import ImageOps
import yaml

from fruitlab.core import IMAGE_EXTENSIONS, NAMES, decode_image, image_paths, sha256, write_json


REVISION = "e138a54a294359eecee3b4261b56dce6b76d9e2f"
PREFIX = f"fruit-{REVISION}/dataset/"


def signature(image):
    sample = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32)
    coefficients = cv2.dct(sample)[:8, :8]
    return int.from_bytes(np.packbits(coefficients > np.median(coefficients)).tobytes())


def describe(data):
    image, _ = decode_image(data)
    return image, digest(data).hexdigest(), signature(image), signature(ImageOps.mirror(image))


def annotations(label, class_map, width, height):
    boxes = []
    for line in label.decode().splitlines():
        parts = line.split()
        if not parts:
            continue
        index, *coordinates = parts
        category = class_map[int(index)]
        if category is None:
            continue
        values = list(map(float, coordinates))
        if len(values) == 4:
            cx, cy, w, h = values
            left, right, top, bottom = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
        elif len(values) >= 6 and len(values) % 2 == 0:
            x, y = values[::2], values[1::2]
            left, right, top, bottom = min(x), max(x), min(y), max(y)
        else:
            raise ValueError(f"Invalid YOLO annotation: {line}")
        x1, x2 = max(0, left * width), min(width, right * width)
        y1, y2 = max(0, top * height), min(height, bottom * height)
        if x1 >= x2 or y1 >= y2:
            raise ValueError(f"Invalid bounding box: {line}")
        area = (x2 - x1) * (y2 - y1)
        boxes.append({"category_id": category + 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                      "area": area, "iscrowd": 0})
    return boxes


def prepare(archive, output, test):
    excluded = []
    test_keys = []
    for path in image_paths(test / "images"):
        _, checksum, normal, mirrored = describe(path.read_bytes())
        test_keys.append((path.relative_to(test).as_posix(), checksum, normal, mirrored))
    if not test_keys:
        raise ValueError("The held-out benchmark has no images.")
    if output.exists():
        raise FileExistsError(f"Use a new dataset output: {output}")
    categories = [{"id": i, "name": name, "supercategory": "fruit"}
                  for i, name in enumerate(NAMES, 1)]
    manifest = []
    fingerprints = {}
    stats = {}
    with ZipFile(archive) as source:
        names = set(source.namelist())
        source_classes = yaml.safe_load(source.read(PREFIX + "data.yaml"))["names"]
        class_map = [NAMES.index(kind) if kind in NAMES else None
                     for label in source_classes for kind in (label.lower().split()[0],)]
        for split in ("train", "valid"):
            prefix = PREFIX + f"{split}/images/"
            members = sorted(name for name in names if name.startswith(prefix)
                             and PurePosixPath(name).suffix.lower() in IMAGE_EXTENSIONS)
            if not members:
                raise ValueError(f"Missing image files for {split}")
            destination = output / split
            destination.mkdir(parents=True)
            images, rows = [], []
            counts = Counter()
            for member in members:
                path = PurePosixPath(member.removeprefix(prefix))
                if path.name != str(path):
                    raise ValueError(f"Unexpected path: {member}")
                data = source.read(member)
                image, checksum, normal, mirrored = describe(data)
                matched = next((name for name, key, a, b in test_keys
                                if checksum == key or min((normal ^ a).bit_count(), (normal ^ b).bit_count()) <= 6), None)
                if matched is None:
                    matched = fingerprints.get(checksum)
                if matched is not None:
                    excluded.append({"split": split, "file": path.name, "matches": matched})
                    continue
                label_path = PREFIX + f"{split}/labels/" + path.with_suffix(".txt").name
                if label_path not in names:
                    raise ValueError(f"Missing annotation: {member}")
                boxes = annotations(source.read(label_path), class_map, *image.size)
                image_id = len(images) + 1
                images.append({"id": image_id, "file_name": path.name, "width": image.width, "height": image.height})
                for box in boxes:
                    rows.append({**box, "id": len(rows) + 1, "image_id": image_id})
                    counts[NAMES[box["category_id"] - 1]] += 1
                counts["negative_images"] += not boxes
                fingerprints[checksum] = f"{split}/{path.name}"
                manifest.append({"split": split, "file": path.name, "sha256": checksum, "boxes": len(boxes)})
                (destination / path.name).write_bytes(data)
            write_json(destination / "_annotations.coco.json", {"images": images, "annotations": rows, "categories": categories})
            stats[split] = {"source_images": len(members), "images": len(images), "boxes": len(rows), **counts}
    report = {"revision": REVISION, "archive_sha256": sha256(archive), "held_out_images": len(test_keys),
              "held_out_phash_distance": 6, "excluded": excluded, "splits": stats, "manifest": manifest}
    write_json(output / "preparation.json", report)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.archive, args.output, args.test), flush=True)


if __name__ == "__main__":
    main()

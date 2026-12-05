"""Verify the manually annotated dataset archives and prepare a matched, de-duplicated COCO comparison."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256 as digest
from io import BytesIO, StringIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageOps
import yaml

from benchmarks.prepare_hbt_v6 import annotations, signature
from fruitlab.core import NAMES, image_paths, sha256, write_json


PHASH_DISTANCE = 6


@dataclass(frozen=True)
class Photo:
    split: str
    name: str
    pixels: bytes
    label: bytes
    size: tuple[int, int]
    format: str
    checksum: str
    normal: int
    mirror: int
    date: str
    source: str
    license: str


def decode(pixels):
    with Image.open(BytesIO(pixels), formats=["JPEG", "PNG", "WEBP"]) as image:
        if getattr(image, "n_frames", 1) != 1 or image.width * image.height > 65_000_000:
            raise ValueError("Expected one static fruit image within the project size limit.")
        exif = image.getexif()
        date = exif.get(36867) or exif.get_ifd(34665).get(36867) or ""
        return ImageOps.exif_transpose(image).convert("RGB"), image.format, str(date)


def load(archive, root, augmented=False):
    result = {}
    with ZipFile(archive) as source:
        config = yaml.safe_load(source.read(f"{root}/data.yaml"))
        if tuple(config["names"].values()) != NAMES:
            raise ValueError(f"{archive} has unexpected classes.")
        manifest = "ordinary_manifest.csv" if augmented else "manifest.csv"
        rows = csv.DictReader(StringIO(source.read(f"{root}/{manifest}").decode("utf-8-sig")))
        aug = {}
        if augmented:
            aug = {
                row["image"]: row
                for row in csv.DictReader(StringIO(source.read(f"{root}/augmentation_manifest.csv").decode("utf-8-sig")))
            }
        for row in rows:
            split = row["split"]
            if split not in ("train", "val"):
                continue
            name, label_name = row["image"], row["label"]
            if not all(
                PurePosixPath(path).parts == (kind, split, PurePosixPath(path).name)
                for path, kind in ((name, "images"), (label_name, "labels"))
            ):
                raise ValueError(f"Unexpected archive path: {name}")
            pixels = source.read(f"{root}/{name}")
            label = source.read(f"{root}/{label_name}")
            checksum = digest(pixels).hexdigest()
            label_hash = digest(label).hexdigest()
            expected = aug[name]["output_sha256"] if augmented else row["image_sha256"]
            if checksum != expected or label_hash != row["label_sha256"]:
                raise ValueError(f"Archive hash mismatch: {name}")
            if augmented and (aug[name]["original_sha256"] != row["image_sha256"]
                              or aug[name]["label_sha256"] != label_hash):
                raise ValueError(f"Augmentation provenance mismatch: {name}")
            image, fmt, date = decode(pixels)
            boxes = annotations(label, range(len(NAMES)), *image.size)
            if image.size != (int(row["width"]), int(row["height"])) or len(boxes) != int(row["boxes"]):
                raise ValueError(f"Archive geometry mismatch: {name}")
            result[name] = Photo(split, name, pixels, label, image.size, fmt, checksum, signature(image),
                                 signature(ImageOps.mirror(image)), date, row["source_image"], row["license_url"])
    return result, aug


def distance(first, second):
    return min((first.normal ^ second.normal).bit_count(), (first.normal ^ second.mirror).bit_count())


def find_near(photo, candidates):
    for candidate in candidates:
        hamming = distance(photo, candidate)
        if photo.checksum == candidate.checksum or hamming <= PHASH_DISTANCE:
            return {"file": photo.name, "match": candidate.name, "distance": hamming,
                    "identical_bytes": photo.checksum == candidate.checksum}
    return None


def public_photos(images):
    if images is None:
        return []
    probes = []
    for path in image_paths(images):
        pixels = path.read_bytes()
        image, fmt, date = decode(pixels)
        probes.append(Photo("public", str(path.relative_to(images)), b"", b"", image.size, fmt,
                            digest(pixels).hexdigest(), signature(image), signature(ImageOps.mirror(image)), date, "", ""))
    if not probes:
        raise ValueError("Public benchmark is empty.")
    return probes


def select(ordinary, benchmark):
    kept = {"train": [], "val": []}
    excluded = []
    known_public = []
    for photo in ordinary.values():
        match = find_near(photo, benchmark)
        if match:
            known_public.append({**match, "split": photo.split})
    for split in ("val", "train"):
        seen = {}
        for photo in ordinary.values():
            if photo.split != split:
                continue
            if photo.checksum in seen:
                excluded.append({"file": photo.name, "match": seen[photo.checksum], "reason": "exact_within_split"})
                continue
            seen[photo.checksum] = photo.name
            candidates = [] if split == "val" else [*kept["val"], *benchmark]
            match = find_near(photo, candidates)
            if match:
                excluded.append({**match, "reason": "train_near_val_or_public"})
                continue
            kept[split].append(photo)
    return kept, excluded, known_public


def describe(photos):
    totals, candidate_team = Counter(), Counter()
    for photo in photos:
        boxes = annotations(photo.label, range(len(NAMES)), *photo.size)
        tags = ["images", "positive" if boxes else "background"]
        counts = Counter(NAMES[box["category_id"] - 1] for box in boxes)
        totals.update(tags)
        totals.update(counts)
        if photo.license:
            totals.update(["known_wikimedia"])
        else:
            candidate_team.update(tags)
            candidate_team.update(counts)
        if photo.date:
            totals.update(["exif_capture_datetime_present"])
    return {"all": dict(totals), "unconfirmed_team_candidate": dict(candidate_team)}


def write_coco(output, selected, members):
    for split, photos in selected.items():
        destination = output / ("valid" if split == "val" else split)
        destination.mkdir(parents=True)
        images, labels = [], []
        for original in photos:
            photo = members[original.name]
            image_id = len(images) + 1
            filename = PurePosixPath(photo.name).name
            pixels = photo.pixels
            if photo.format == "WEBP":
                filename = Path(filename).stem + ".png"
                resized, _, _ = decode(photo.pixels)
                stream = BytesIO()
                resized.save(stream, format="PNG")
                pixels = stream.getvalue()
            (destination / filename).write_bytes(pixels)
            width, height = photo.size
            images.append({"id": image_id, "file_name": filename, "width": width, "height": height})
            for box in annotations(photo.label, range(len(NAMES)), width, height):
                labels.append({**box, "id": len(labels) + 1, "image_id": image_id})
        write_json(destination / "_annotations.coco.json", {
            "images": images, "annotations": labels,
            "categories": [{"id": i, "name": label, "supercategory": "fruit"} for i, label in enumerate(NAMES, 1)],
        })


def prepare(args):
    ordinary, _ = load(args.ordinary, "ordinary")
    mild, augmentation = load(args.mild, "augmented_mild", augmented=True)
    previous, _ = load(args.csv, "fruits_yolo_csv")
    if ordinary.keys() != mild.keys():
        raise ValueError("Ordinary and mild splits differ in membership.")
    for photo in ordinary.values():
        candidate = mild[photo.name]
        if photo.label != candidate.label or photo.size != candidate.size:
            raise ValueError(f"Mild changed the annotation or geometry: {photo.name}")
        if photo.split == "val" and photo.pixels != candidate.pixels:
            raise ValueError(f"Mild altered validation data: {photo.name}")
    benchmark = public_photos(args.public_images)
    selected, excluded, known_public = select(ordinary, benchmark)
    sources = {"ordinary": ordinary, "augmented_mild": mild, "fruits_yolo_csv": previous}
    report = {
        "sha256": {key: sha256(value) for key, value in
                   {"ordinary": args.ordinary, "augmented_mild": args.mild, "fruits_yolo_csv": args.csv}.items()},
        "counts_by_archive": {source: {split: describe(photo for photo in photos.values() if photo.split == split)
                                       for split in ("train", "val")} for source, photos in sources.items()},
        "ordinary_vs_csv": {
            "only_ordinary": sorted(ordinary.keys() - previous.keys()),
            "only_csv": sorted(previous.keys() - ordinary.keys()),
            "same_name_changed_labels": sorted(name for name in ordinary.keys() & previous.keys()
                                               if ordinary[name].label != previous[name].label),
        },
        "mild_train_operations_before_filter": dict(Counter(augmentation[photo.name]["operation"]
                                                            for photo in ordinary.values() if photo.split == "train")),
        "mild_train_operations_after_filter": dict(Counter(augmentation[photo.name]["operation"]
                                                           for photo in selected["train"])),
        "perceptual_hash_distance": PHASH_DISTANCE,
        "public_images_checked": len(benchmark),
        "possible_public_matches": known_public,
        "excluded": excluded,
        "retained": {split: describe(photos) for split, photos in selected.items()},
        "provenance": "Wikimedia photos are known external. A missing Wikimedia link does not certify team capture.",
    }
    write_json(args.report, report)
    for name in ("ordinary", "augmented_mild"):
        write_coco(args.output / name, selected, sources[name])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ordinary", "mild", "csv", "output", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--public-images", type=Path)
    args = parser.parse_args()
    report = prepare(args)
    print({"retained": report["retained"], "excluded": len(report["excluded"]),
           "possible_public_matches": len(report["possible_public_matches"])}, flush=True)


if __name__ == "__main__":
    main()

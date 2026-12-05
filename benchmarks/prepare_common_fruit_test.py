"""Combine existing labeled fruit tests while keeping exactly one copy per image hash."""

import argparse
from collections import Counter
from pathlib import Path
from shutil import copyfile

from fruitlab.core import NAMES, decode_image, image_paths, sha256, write_json
from fruitlab.dataset import read_labels


def same_annotations(first, second):
    a = sorted((b.category, b.xyxy) for b in first)
    b = sorted((b.category, b.xyxy) for b in second)
    return len(a) == len(b) and all(c == d and all(abs(x-y) <= .0001 for x, y in zip(q, r))
                                   for (c, q), (d, r) in zip(a, b))


def prepare(sources, output):
    records, origins, overlaps = [], {}, []
    counts = Counter()
    for source_name, source in sources:
        images = list(image_paths(source / "images"))
        if not images:
            raise ValueError(f"No images in {source}")
        for path in images:
            relative = path.relative_to(source / "images")
            label = (source / "labels" / relative).with_suffix(".txt")
            photo, _ = decode_image(path.read_bytes())
            truth = read_labels(label, *photo.size)
            checksum = sha256(path)
            output_name = Path(source_name) / relative
            sample = {"source": source_name, "file_name": output_name.as_posix(), "image_sha256": checksum}
            if checksum in origins:
                original, existing = origins[checksum]
                if not same_annotations(existing, truth):
                    raise ValueError(f"Labels conflict for identical files {original['file_name']} and {output_name}")
                overlaps.append({"kept": original["file_name"], "duplicate": output_name.as_posix(), "image_sha256": checksum})
                continue
            origins[checksum] = sample, truth
            records.append((sample, path, label))
            counts.update(NAMES[b.category] for b in truth)
    output.mkdir(parents=True, exist_ok=False)
    for sample, photo, label in records:
        relative = Path(sample["file_name"])
        image_target = output / "images" / relative
        label_target = (output / "labels" / relative).with_suffix(".txt")
        image_target.parent.mkdir(parents=True, exist_ok=True)
        label_target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(photo, image_target)
        copyfile(label, label_target)
    write_json(output / "manifest.json", {"images": len(records), "duplicates": overlaps, "class_counts": dict(counts),
                                         "kept_per_source": dict(Counter(r[0]["source"] for r in records)),
                                         "records": [r[0] for r in records]})
    return len(records), len(overlaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs=2, action="append", metavar=("NAME", "LABELED_ROOT"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    names = [name for name, _ in options.source]
    if len(set(names)) != len(names) or any(Path(name).name != name or name in ("", ".", "..") for name in names):
        parser.error("Source names must be distinct directory names.")
    images, duplicates = prepare([(name, Path(path)) for name, path in options.source], options.output)
    print(f"Kept {images} images, removed {duplicates} exact duplicates.")


if __name__ == "__main__":
    main()

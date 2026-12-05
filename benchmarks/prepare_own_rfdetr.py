"""Prepare a separately audited, team-shot YOLO dataset for RF-DETR."""

import argparse
from pathlib import Path

from fruitlab.core import NAMES, decode_image, image_paths, sha256, write_atomic, write_json
from fruitlab.dataset import audit_dataset, label_path, read_labels
from fruitlab.metrics import xywh


def prepare(dataset, output):
    audit = audit_dataset(dataset)
    if audit["problems"]:
        raise ValueError("\n".join(audit["problems"]))
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    categories = [{"id": i, "name": name, "supercategory": "fruit"} for i, name in enumerate(NAMES, 1)]
    manifest = []
    for split, coco_split in (("train", "train"), ("val", "valid")):
        split_root = dataset / "images" / split
        destination = output / coco_split
        images, annotations = [], []
        for image_id, original in enumerate(image_paths(split_root), 1):
            relative = original.relative_to(split_root)
            label = label_path(dataset, Path(split) / relative)
            data = original.read_bytes()
            image, fmt = decode_image(data)
            name = f"{image_id:04d}-{original.stem}" + (".png" if fmt == "PNG" else ".jpg")
            write_atomic(destination / name, data)
            images.append({"id": image_id, "file_name": name, "width": image.width, "height": image.height})
            for box in read_labels(label, *image.size):
                x, y, w, h = xywh(box)
                annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                    "category_id": box.category + 1, "bbox": [x, y, w, h],
                                    "area": w * h, "iscrowd": 0})
            manifest.append({"split": split, "scene": relative.parts[0], "source": relative.as_posix(),
                             "name": name, "image_sha256": sha256(original), "label_sha256": sha256(label)})
        write_json(destination / "_annotations.coco.json",
                   {"images": images, "annotations": annotations, "categories": categories})
    write_json(output / "audit.json", audit)
    write_json(output / "manifest.json", manifest)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Grouped and labelled images actually shot by the team")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = prepare(args.dataset, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка подготовки собственной съёмки: {error}\n")
    print(f"RF-DETR: {result['splits']['train']['images']} train, {result['splits']['val']['images']} valid.")


if __name__ == "__main__":
    main()

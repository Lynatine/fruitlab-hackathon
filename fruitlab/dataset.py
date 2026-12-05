from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .core import Box, NAMES, decode_image, encode_image, image_paths, write_atomic


DEFAULT_DATASET = Path("dataset")
SPLITS = ("train", "val")


@dataclass(frozen=True)
class Frame:
    name: str
    width: int
    height: int
    truth: tuple[Box, ...] = ()
    predictions: tuple[Box, ...] = ()


def label_path(dataset, name):
    return (dataset / "labels" / name).with_suffix(".txt")


def read_labels(path, width, height):
    if not path.is_file():
        raise ValueError(f"Нет разметки {path}. Для отрицательного кадра нужен пустой файл.")
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            category, cx, cy, w, h = line.split()
            cx, cy, w, h = map(float, (cx, cy, w, h))
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            if not (-1e-6 <= x1 < x2 <= 1 + 1e-6 and -1e-6 <= y1 < y2 <= 1 + 1e-6):
                raise ValueError("Рамка выходит за границы фотографии.")
            boxes.append(Box(int(category), (max(0, x1) * width, max(0, y1) * height,
                                            min(1, x2) * width, min(1, y2) * height)))
        except ValueError as error:
            raise ValueError(f"{path}, строка {line_number}: некорректная рамка YOLO.") from error
    return tuple(boxes)


def write_labels(path, boxes, width, height):
    rows = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy
        if x2 > width or y2 > height:
            raise ValueError("Рамка выходит за границы фотографии.")
        cx, cy = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
        w, h = (x2 - x1) / width, (y2 - y1) / height
        rows.append(f"{box.category} {cx:.10f} {cy:.10f} {w:.10f} {h:.10f}\n")
    write_atomic(path, "".join(rows).encode())


def import_scenes(source, dataset):
    """Normalize orientation and bound training copies to 2048 pixels on the long side."""
    if source.resolve() == dataset.resolve() or dataset.resolve().is_relative_to(source.resolve()):
        raise ValueError("Папка исходников должна находиться отдельно от датасета.")
    copied = skipped = 0
    for split in SPLITS:
        split_root = source / split
        for path in image_paths(split_root):
            relative = path.relative_to(split_root)
            if len(relative.parts) < 2:
                raise ValueError(f"Поместите снимок в папку серии: {path}")
            image, image_format = decode_image(path.read_bytes())
            image.thumbnail((2048, 2048))
            name = relative.with_name(relative.name + (".png" if image_format == "PNG" else ".jpg"))
            target = dataset / "images" / split / name
            if target.is_file():
                skipped += 1
                continue
            if (dataset / "images" / ("val" if split == "train" else "train") / name.parts[0]).exists():
                raise ValueError(f"Серия {name.parts[0]} уже есть в другой части.")
            write_atomic(target, encode_image(image, image_format))
            copied += 1
    if not copied and not skipped:
        raise ValueError(f"В {source} нужны снимки JPEG/PNG в папках train/<серия> и val/<серия>.")
    return {"imported": copied, "already_present": skipped}


def audit_dataset(dataset):
    stats = {}
    issues = []
    groups = {}
    fingerprints = {}
    for split in SPLITS:
        images = image_paths(dataset / "images" / split)
        occurrences = Counter()
        positives = negatives = unlabeled = 0
        for image_path in images:
            name = image_path.relative_to(dataset / "images")
            if len(name.parts) < 3:
                issues.append(f"Нет папки серии для {name}.")
            else:
                previous_split = groups.setdefault(name.parts[1], split)
                if previous_split != split:
                    issues.append(f"Серия {name.parts[1]} присутствует в обеих частях.")
            try:
                image, _ = decode_image(image_path.read_bytes())
                fingerprint = (image.size, sha256(image.tobytes()).hexdigest())
                duplicate = fingerprints.setdefault(fingerprint, name)
                if duplicate != name:
                    issues.append(f"Дубликат снимка {name}: {duplicate}.")
                label = label_path(dataset, name)
                if not label.is_file():
                    unlabeled += 1
                    continue
                boxes = read_labels(label, *image.size)
            except (OSError, ValueError) as error:
                issues.append(f"{name}: {error}")
                continue
            if boxes:
                positives += 1
                occurrences.update(box.category for box in boxes)
            else:
                negatives += 1
        stats[split] = {"images": len(images), "positive": positives, "negative": negatives,
                        "unlabeled": unlabeled, "instances": {c: occurrences[i] for i, c in enumerate(NAMES)}}
        if unlabeled:
            issues.append(f"{split}: кадров без подтверждённой разметки — {unlabeled}.")
        min_images, min_negative, min_instances = (150, 30, 40) if split == "train" else (50, 10, 15)
        if len(images) < min_images or negatives < min_negative:
            issues.append(f"{split}: нужно ≥{min_images} кадров, в том числе ≥{min_negative} отрицательных.")
        for category, count in stats[split]["instances"].items():
            if count < min_instances:
                issues.append(f"{split}/{category}: {count}, нужно ≥{min_instances} экземпляров.")
    stats["total"] = {key: sum(stats[split][key] for split in SPLITS)
                      for key in ("images", "positive", "negative", "unlabeled")}
    stats["total"]["instances"] = {c: sum(stats[split]["instances"][c] for split in SPLITS) for c in NAMES}
    if stats["total"]["positive"] < 160:
        issues.append("Во всём наборе нужно ≥160 положительных кадров.")
    for category, count in stats["total"]["instances"].items():
        if count < 60:
            issues.append(f"Всего/{category}: {count}, нужно ≥60 экземпляров.")
    return {"splits": stats, "problems": list(dict.fromkeys(issues))}

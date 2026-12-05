from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self

from PIL import Image, ImageOps, UnidentifiedImageError


NAMES = ("apple", "banana", "pear", "orange")
RUSSIAN = ("Яблоко", "Банан", "Груша", "Апельсин")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD = 25 * 1024 * 1024
MAX_PIXELS = 65_000_000


@dataclass(frozen=True, slots=True)
class Box:
    category: int
    xyxy: tuple[float, float, float, float]
    confidence: float = 1.0

    def __post_init__(self):
        x1, y1, x2, y2 = self.xyxy
        if type(self.category) is not int or not 0 <= self.category < len(NAMES):
            raise ValueError("Неизвестный класс объекта.")
        if not all(isfinite(x) for x in self.xyxy) or not (0 <= x1 < x2 and 0 <= y1 < y2):
            raise ValueError("Некорректные координаты рамки.")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Некорректная уверенность.")

    def as_dict(self):
        return {"category_id": self.category + 1, "class": NAMES[self.category],
                "confidence": self.confidence, "xyxy": list(self.xyxy)}

    @classmethod
    def from_dict(cls, data) -> Self:
        return cls(data["category_id"] - 1, tuple(data["xyxy"]), data.get("confidence", 1.0))


def counts(boxes):
    tally = Counter(box.category for box in boxes)
    return {name: tally[i] for i, name in enumerate(NAMES)}


def decode_image(data):
    """Use EXIF orientation for both coordinates and the image displayed to the user."""
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Фото превышает 65 мегапикселей.")
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Выберите один статичный кадр.")
            return ImageOps.exif_transpose(source).convert("RGB"), source.format
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Выберите корректное фото JPEG или PNG.") from error


def encode_image(image, image_format):
    stream = BytesIO()
    options = {"quality": 95} if image_format == "JPEG" else {}
    image.save(stream, format=image_format, **options)
    return stream.getvalue()


def image_paths(root):
    return sorted(path for path in root.rglob("*") if path.is_file() and not path.name.startswith(".")
                  and path.suffix.lower() in IMAGE_EXTENSIONS)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    write_atomic(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


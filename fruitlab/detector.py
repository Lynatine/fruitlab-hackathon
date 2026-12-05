from dataclasses import dataclass
import json
import os
from pathlib import Path
from threading import Lock

from .core import Box, NAMES, sha256, write_json


RUNTIME = Path(".fruitlab")
DEFAULT_MODEL = Path("model.json")
DEFAULT_PRETRAINED = RUNTIME / "pretrained" / "yolo26s-objv1-150.pt"


def yolo():
    settings_root = os.environ.setdefault("YOLO_CONFIG_DIR", str((RUNTIME / "ultralytics").resolve()))
    Path(settings_root).expanduser().mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    return YOLO


@dataclass(frozen=True)
class ModelConfig:
    weights: Path
    digest: str
    imgsz: int = 640
    confidence: float = 0.25
    ap_floor: float = 0.001
    nms_iou: float = 0.6
    max_det: int = 100
    pretrained: bool = False

    def __post_init__(self):
        if not 0 < self.ap_floor <= self.confidence <= 1 or not 0 < self.nms_iou <= 1:
            raise ValueError("Некорректные пороги модели.")
        if self.imgsz < 32 or self.imgsz % 32 or self.max_det != 100:
            raise ValueError("Размер входа должен быть кратен 32, лимит детекций — 100.")
        if type(self.pretrained) is not bool:
            raise ValueError("Поле pretrained должно быть true или false.")

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["schema"] != 1 or tuple(data["classes"]) != NAMES:
            raise ValueError("Несовместимый формат конфигурации модели.")
        return cls(path.parent / data["weights"], data["sha256"], data["imgsz"], data["confidence"],
                   data["ap_floor"], data["nms_iou"], data["max_det"], data.get("pretrained", False))

    def save(self, path):
        write_json(path, {"schema": 1, **self.settings(),
                          "weights": os.path.relpath(self.weights.resolve(), path.parent.resolve())})

    def settings(self):
        return {"classes": list(NAMES), "sha256": self.digest, "imgsz": self.imgsz,
                "confidence": self.confidence, "ap_floor": self.ap_floor,
                "nms_iou": self.nms_iou, "max_det": self.max_det, "pretrained": self.pretrained}


class Detector:
    def __init__(self, config, device="cpu", *, aliases=None):
        if sha256(config.weights) != config.digest:
            raise ValueError("Контрольная сумма весов отличается от model.json.")
        self.config = config
        self.device = device
        self.model = yolo()(str(config.weights))
        if self.model.task != "detect":
            raise ValueError("Требуются веса модели детекции объектов.")
        names = {int(i): name.casefold() for i, name in self.model.names.items()}
        if aliases:
            names = {i: aliases.get(name, name) for i, name in names.items()}
        self.categories = {i: NAMES.index(name) for i, name in names.items() if name in NAMES}
        if sorted(self.categories.values()) != list(range(len(NAMES))):
            raise ValueError("В весах должны быть классы apple, banana, pear и orange.")
        if not config.pretrained and len(names) != len(NAMES):
            raise ValueError("Итоговая конфигурация требует модели, обученной на четырёх классах.")
        self.lock = Lock()

    @property
    def weights_file(self):
        return self.config.weights.name

    def predict(self, image):
        config = self.config
        with self.lock:
            result = self.model.predict(image, conf=config.ap_floor, iou=config.nms_iou,
                                        imgsz=config.imgsz, max_det=config.max_det,
                                        classes=list(self.categories),
                                        device=self.device, verbose=False, augment=False)[0]
            rows = result.boxes.data.cpu().tolist()
        return [Box(self.categories[int(category)], (x1, y1, x2, y2), score)
                for x1, y1, x2, y2, score, category in rows if x2 > x1 and y2 > y1]

    def predict_working(self, image):
        return [box for box in self.predict(image) if box.confidence >= self.config.confidence]


def load_detector(path, device="cpu"):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["schema"] == 2:
        from .ensemble import EnsembleConfig, EnsembleDetector

        return EnsembleDetector(EnsembleConfig.from_json(path, data), device)
    return Detector(ModelConfig.load(path), device)

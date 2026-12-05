from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from .core import Box, NAMES, sha256
from .detector import Detector, ModelConfig, yolo
from .metrics import iou


@dataclass(frozen=True)
class Source:
    name: str
    config: ModelConfig
    aliases: dict
    prompts: Path | None
    prompt_digest: str | None


@dataclass(frozen=True)
class CandidateRule:
    source: str
    confidence: float
    confirmation_source: str | None = None
    confirmation: float | None = None

    def settings(self):
        details = {"source": self.source, "confidence": self.confidence}
        if self.confirmation is not None:
            details["confirmation"] = {"source": self.confirmation_source, "confidence": self.confirmation}
        return details


@dataclass(frozen=True)
class ClassRule:
    primary: CandidateRule
    extras: tuple[CandidateRule, ...]

    def settings(self):
        return {**self.primary.settings(), "extras": [extra.settings() for extra in self.extras]}


@dataclass(frozen=True)
class EnsembleConfig:
    sources: tuple[Source, ...]
    rules: tuple[ClassRule, ...]
    overlap_iou: float
    cross_class_iou: float | None
    pretrained: bool = True

    @property
    def confidence(self):
        return min(candidate.confidence for rule in self.rules for candidate in (rule.primary, *rule.extras))

    @classmethod
    def from_json(cls, path, data):
        sources = []
        ap_floor = data["ap_floor"]
        common = dict(imgsz=data["imgsz"], confidence=0.25, ap_floor=ap_floor,
                      nms_iou=data["nms_iou"], max_det=data["max_det"], pretrained=True)
        for name, options in data["sources"].items():
            weights = path.parent / options["weights"]
            config = ModelConfig(weights, options["sha256"], **common)
            prompt = options.get("prompts")
            sources.append(Source(name, config, options.get("aliases", {}),
                                  path.parent / prompt["file"] if prompt else None,
                                  prompt["sha256"] if prompt else None))
        if set(data["rules"]) != set(NAMES):
            raise ValueError("Нужны правила для всех четырёх целевых классов.")
        rules = []
        used_sources = set()
        for name in NAMES:
            rule = data["rules"][name]
            primary = CandidateRule(rule["source"], rule["confidence"])
            extras = []
            values = [primary.confidence]
            used_sources.add(primary.source)
            for entry in rule.get("extras", ()):
                confirm = entry.get("confirmation")
                extra = CandidateRule(entry["source"], entry["confidence"],
                                      confirm["source"] if confirm else None,
                                      confirm["confidence"] if confirm else None)
                extras.append(extra)
                used_sources.add(extra.source)
                values.append(extra.confidence)
                if confirm:
                    used_sources.add(extra.confirmation_source)
                    values.append(extra.confirmation)
            if any(not ap_floor <= value <= 1 for value in values):
                raise ValueError(f"{name}: порог правила за пределами диапазона модели.")
            rules.append(ClassRule(primary, tuple(extras)))
        if used_sources != {source.name for source in sources}:
            raise ValueError("Источники правил не совпадают со списком весов.")
        overlap = data["overlap_iou"]
        cross_class = data.get("cross_class_iou")
        if not 0 < overlap <= 1 or (cross_class is not None and not 0 < cross_class <= 1):
            raise ValueError("Некорректный порог IoU для объединения рамок.")
        return cls(tuple(sources), tuple(rules), overlap, cross_class)

    def settings(self):
        return {
            "classes": list(NAMES),
            "strategy": "class-rules",
            "ap_scope": "after_class_rules",
            "confidence": self.confidence,
            "overlap_iou": self.overlap_iou,
            "cross_class_iou": self.cross_class_iou,
            "pretrained": self.pretrained,
            "rules": {name: rule.settings() for name, rule in zip(NAMES, self.rules)},
            "sources": {
                source.name: {
                    "weights_file": source.config.weights.name,
                    **source.config.settings(),
                    **({"aliases": source.aliases} if source.aliases else {}),
                    **({"prompt_sha256": source.prompt_digest, "end2end": True} if source.prompts else {}),
                }
                for source in self.sources
            },
        }


class PromptDetector:
    def __init__(self, source, device):
        if sha256(source.config.weights) != source.config.digest or sha256(source.prompts) != source.prompt_digest:
            raise ValueError("Контрольная сумма весов или подсказок YOLOE отличается от конфигурации.")
        from ultralytics import YOLOE

        yolo()
        self.model = YOLOE(source.config.weights)
        self.model.load_prompt_embeddings(source.prompts)
        if set(self.model.names) != set(range(len(NAMES))):
            raise ValueError("Порядок подсказок должен соответствовать четырём целевым классам.")
        self.device = device
        self.config = source.config
        self.lock = Lock()

    def predict(self, image):
        with self.lock:
            result = self.model.predict(image, imgsz=self.config.imgsz, conf=self.config.ap_floor,
                                        iou=self.config.nms_iou, max_det=self.config.max_det,
                                        device=self.device, verbose=False, nms=False)[0]
            rows = result.boxes.data.cpu().tolist()
        return [Box(int(category), (x1, y1, x2, y2), score)
                for x1, y1, x2, y2, score, category in rows if x2 > x1 and y2 > y1]


class EnsembleDetector:
    def __init__(self, config, device="cpu"):
        self.config = config
        self.device = device
        self.detectors = {
            source.name: (PromptDetector(source, device) if source.prompts
                          else Detector(source.config, device, aliases=source.aliases))
            for source in config.sources
        }

    @property
    def weights_file(self):
        return " + ".join(source.config.weights.name for source in self.config.sources)

    def predict(self, image):
        predictions = {name: detector.predict(image) for name, detector in self.detectors.items()}
        return select_boxes(predictions, self.config)

    def predict_working(self, image):
        return self.predict(image)


def select_boxes(predictions, config):
    results = []
    overlap = config.overlap_iou
    for category, rule in enumerate(config.rules):
        kept = _candidates(predictions, category, rule.primary.source, rule.primary.confidence)
        for extra in rule.extras:
            candidates = _candidates(predictions, category, extra.source, extra.confidence)
            confirm = (_candidates(predictions, category, extra.confirmation_source, extra.confirmation)
                       if extra.confirmation is not None else ())
            for box in sorted(candidates, key=lambda item: -item.confidence):
                if extra.confirmation is not None and not any(iou(box, candidate) >= overlap for candidate in confirm):
                    continue
                if not any(iou(box, candidate) >= overlap for candidate in kept):
                    kept.append(box)
        results.extend(kept)
    if config.cross_class_iou is None:
        return results
    selected = []
    for box in sorted(results, key=lambda item: -item.confidence):
        if not any(box.category != other.category and iou(box, other) >= config.cross_class_iou for other in selected):
            selected.append(box)
    return selected


def _candidates(predictions, category, source, confidence):
    return [box for box in predictions[source] if box.category == category and box.confidence >= confidence]

from math import isfinite


OVERALL_METRICS = ("map50", "map50_95", "macro_f1", "count_mae")
CLASS_METRICS = ("precision", "recall", "f1")


def _metric_value(report, name):
    value = report.get(name)
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"В отчёте отсутствует числовая метрика {name}.")
    if name in ("map50", "map50_95") and value == -1:
        # COCOeval returns -1 when there is no ground truth for AP.
        return None
    return value


def _metric_deltas(reference, candidate, names):
    deltas = {}
    for name in names:
        first = _metric_value(reference, name)
        second = _metric_value(candidate, name)
        delta = second - first if first is not None and second is not None else None
        deltas[name] = {"reference": first, "candidate": second, "delta": delta}
    return deltas


def _conditions(report):
    fields = ("device", "weights_file", "match_iou")
    conditions = {name: report[name] for name in fields if name in report}
    for group in ("model", "software"):
        settings = report.get(group, {})
        if not isinstance(settings, dict):
            raise ValueError(f"Некорректный раздел настроек {group} в отчёте.")
        conditions.update({f"{group}.{name}": value for name, value in settings.items()})
    if "confidence" in report:
        conditions.setdefault("model.confidence", report["confidence"])
    return conditions


def compare_reports(reference, candidate):
    """Compare two labeled evaluation runs on the same images and annotations."""
    if not isinstance(reference, dict) or not isinstance(candidate, dict):
        raise ValueError("Оба отчёта должны быть JSON-объектами.")
    reference_classes = reference.get("per_class")
    candidate_classes = candidate.get("per_class")
    if not all(isinstance(classes, dict) and classes for classes in (reference_classes, candidate_classes)):
        raise ValueError("Для сравнения нужны два прогона с разметкой (--labels).")
    dataset_sha256 = reference.get("dataset_sha256")
    candidate_sha256 = candidate.get("dataset_sha256")
    if not all(isinstance(digest, str) and digest for digest in (dataset_sha256, candidate_sha256)):
        raise ValueError("В отчётах должна быть контрольная сумма выборки dataset_sha256.")
    if dataset_sha256 != candidate_sha256:
        raise ValueError("У прогонов разные изображения или разметка.")
    if reference_classes.keys() != candidate_classes.keys():
        raise ValueError("В отчётах разные наборы классов.")

    first_conditions = _conditions(reference)
    second_conditions = _conditions(candidate)
    changes = {}
    for name in sorted(first_conditions.keys() | second_conditions.keys()):
        first, second = first_conditions.get(name), second_conditions.get(name)
        if first != second:
            changes[name] = {"reference": first, "candidate": second}

    per_class = {}
    for name, first in reference_classes.items():
        second = candidate_classes[name]
        if not isinstance(first, dict) or not isinstance(second, dict):
            raise ValueError(f"Некорректные метрики класса {name}.")
        metrics = CLASS_METRICS
        if "count_mae" in first and "count_mae" in second:
            metrics += ("count_mae",)
        per_class[name] = _metric_deltas(first, second, metrics)

    return {
        "dataset_sha256": dataset_sha256,
        "images": reference.get("images"),
        "changes": changes,
        "metrics": _metric_deltas(reference, candidate, OVERALL_METRICS),
        "per_class": per_class,
    }

from PIL import ImageDraw, ImageFont

from .core import NAMES, counts, decode_image, encode_image, write_atomic, write_json


def draw_detections(image, boxes):
    annotated = image.copy()
    drawing = ImageDraw.Draw(annotated)
    font = ImageFont.load_default(size=max(14, min(image.size) // 52))
    colors = ("#c5264a", "#eec22f", "#81c34a", "#f28426")
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy
        color = colors[box.category]
        drawing.rectangle((x1, y1, x2, y2), outline=color, width=max(2, min(image.size) // 300))
        label = f"{NAMES[box.category]} {box.confidence:.2f}"
        left, top, right, bottom = drawing.textbbox((0, 0), label, font=font, anchor="lt")
        width, height = right - left + 10, bottom - top + 8
        x = max(0, min(x1, image.width - width))
        y = max(0, min(y1 - height, image.height - height))
        drawing.rectangle((x, y, x + width, y + height), fill=color)
        text_color = "white" if box.category == 0 else "#151515"
        drawing.text((x + 5, y + 4), label, fill=text_color, font=font, anchor="lt")
    return annotated


def process_photo(source, output, detector, *, mode):
    image, _ = decode_image(source.read_bytes())
    boxes = detector.predict_working(image)
    result = {
        "file_name": source.name,
        "width": image.width,
        "height": image.height,
        "counts": counts(boxes),
        "detections": [box.as_dict() for box in boxes],
        "model": {"mode": mode, "weights_file": detector.weights_file,
                  "device": detector.device, **detector.config.settings()},
    }
    annotation = output / f"{source.stem}.annotated.jpg"
    report = output / f"{source.stem}.detections.json"
    write_atomic(annotation, encode_image(draw_detections(image, boxes), "JPEG"))
    write_json(report, result)
    return result, annotation, report

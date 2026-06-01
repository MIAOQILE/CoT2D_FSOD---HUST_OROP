import os
import json
import re
from PIL import Image, ImageDraw
from Eagle.Embodied.locateanything_worker import LocateAnythingWorker

# Parse detection results
def parse_boxes(answer, image_width, image_height):
    boxes = []
    for m in re.finditer(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>", answer):
        x1, y1, x2, y2 = [int(g) for g in m.groups()]
        boxes.append((
            x1 / 1000 * image_width,
            y1 / 1000 * image_height,
            x2 / 1000 * image_width,
            y2 / 1000 * image_height
        ))
    return boxes

# IoU calculation
def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0 else 0

# Main workflow
def locate(img_path, phrase, worker):
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    results = []
    kept_boxes = []

    # Iterate through phrases
    for phrase in phrases:
        phrase_text = phrase["phrase"]
        category_id = phrase["category_id"]

        result = worker.ground_multi(img, phrase_text)
        boxes = parse_boxes(result["answer"], w, h)

        for box in boxes:
            x1, y1, x2, y2 = box
            x_min, x_max = sorted([x1, x2])
            y_min, y_max = sorted([y1, y2])
            new_box = (x_min, y_min, x_max, y_max)

            # IoU suppression
            suppress = False
            for prev_box in kept_boxes:
                if iou(new_box, prev_box) > 0.7:
                    suppress = True
                    break
            if suppress:
                continue

            kept_boxes.append(new_box)
            results.append({
                "category_id": category_id,
                "bbox": [x_min, y_min, x_max, y_max]
            })
    return results

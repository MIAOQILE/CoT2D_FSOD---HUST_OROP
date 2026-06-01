import os
import cv2
import base64
import json
from openai import OpenAI

# === Initialize model client ===
client = OpenAI(
    api_key="sk-",  # Replace with your API key
    base_url="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
)

def reflect(img_path, rois, summary_text, readme_text, classes_map):
    # Load image
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # Draw red bounding boxes (adaptive thickness)
    thickness = max(1, int(min(h, w) / 200))
    img_drawn = img.copy()
    for r in rois:
        x_min, y_min, x_max, y_max = map(int, r["bbox"])
        cv2.rectangle(img_drawn, (x_min, y_min), (x_max, y_max), (0, 0, 255), thickness)

    # Encode image to base64
    _, buf = cv2.imencode(".jpg", img_drawn)
    img_base64 = base64.b64encode(buf).decode("utf-8")

    # Convert ROIs to relative coordinates (3 decimals)
    rel_rois = []
    for r in rois:
        x_min, y_min, x_max, y_max = r["bbox"]
        rel_rois.append({
            "category_id": r.get("category_id", -1),
            "bbox": [
                round(x_min / w, 3),
                round(y_min / h, 3),
                round(x_max / w, 3),
                round(y_max / h, 3)
            ]
        })

    # === Construct prompt with strict output format ===
    prompt = f"""
    You are a dataset reflection assistant.

    Task:
    - Read the dataset README and detection summary carefully.
    - Evaluate candidate ROIs and remove those that clearly deviate from annotation preferences
      (wrong scale, wrong object, misaligned, redundant).
    - Keep only valid ROIs.

    Output requirements:
    - STRICTLY output JSON only, no explanations or extra text.
    - Format:
    [
      {{
        "category_id": int,
        "bbox": [x_min, y_min, x_max, y_max]  // relative coordinates, 0–1, 3 decimals
      }}
    ]

    Dataset introduction:
    {readme_text}

    Dataset detection guidance summary:
    {summary_text}

    Classes mapping (id -> name):
    {json.dumps(classes_map, ensure_ascii=False)}

    Candidate ROIs:
    {json.dumps(rel_rois, ensure_ascii=False)}
    """

    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
        ]
    }]

    completion = client.chat.completions.create(
        model="kimi-k2.6",
        messages=messages,
        extra_body={"enable_thinking": False},
        stream=False
    )

    filtered_json = completion.choices[0].message.content
    filtered_rois = json.loads(match.group(0).strip())

    # Convert back to pixel coordinates (2 decimals)
    final_rois = []
    for r in filtered_rois:
        x_min, y_min, x_max, y_max = r["bbox"]
        final_rois.append({
            "category_id": r["category_id"],
            "bbox": [
                round(x_min * w, 2),
                round(y_min * h, 2),
                round(x_max * w, 2),
                round(y_max * h, 2)
            ]
        })

    return final_rois
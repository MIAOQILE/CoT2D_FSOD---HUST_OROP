import os
import base64
import json
import cv2
import re
from openai import OpenAI
import sys
import random
from Eagle.Embodied.locateanything_worker import LocateAnythingWorker
from detector2 import locate
from reflection import reflect

# === Initialize model client ===
client = OpenAI(
    api_key="sk-",  # Replace with your API key
    base_url="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
)

PROGRESS_FILE = "progress.json"

# Initialize LocateAnything worker
worker = LocateAnythingWorker("nvidia/LocateAnything-3B")

def load_progress():
    """Load processed filenames from progress.json."""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()

def save_progress(done_files):
    """Save processed filenames to progress.json."""
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(list(done_files), f, ensure_ascii=False, indent=2)

# === Run model (single-stage detection) ===
def run_model(img_path, base_prompt, h, w):
    """Send image and prompt to the model, return bounding boxes in pixel coordinates."""
    with open(img_path, "rb") as f:
        img_base64 = base64.b64encode(f.read()).decode("utf-8")

    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": base_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
        ]
    }]

    completion = client.chat.completions.create(
        model="kimi-k2.6",
        messages=messages,
        extra_body={"enable_thinking": False},
        stream=False
    )

    roi_json = completion.choices[0].message.content
    # NOTE: You need to parse JSON safely here. `match` is undefined in your snippet.
    results = json.loads(roi_json.strip())

    # If results contain candidate instances, refine with locateanything
    if isinstance(results, dict) and "instances" in results:
        boxes = locate(img_path, results, worker)
    else:
        boxes = results

    # Convert relative coordinates to pixel coordinates (2 decimals)
    for r in boxes:
        x_min, y_min, x_max, y_max = r["bbox"]
        r["bbox"] = [
            round(x_min * w, 2),
            round(y_min * h, 2),
            round(x_max * w, 2),
            round(y_max * h, 2)
        ]
    return boxes

# === Dataset processing function ===
def process_dataset(dataset_dir):
    """Process one dataset folder: run detection, reflection, and save results."""
    readme_file = os.path.join(dataset_dir, "README.dataset.txt")
    with open(readme_file, "r", encoding="utf-8") as f:
        readme_text = f.read()

    test_dir = os.path.join(dataset_dir, "test")
    out_root = dataset_dir.replace("rf20vl_dataset", "results")
    os.makedirs(out_root, exist_ok=True)

    done_files = load_progress()

    # Load annotations
    ann_file = os.path.join(dataset_dir, "test/_annotations.ovdg.jsonl")
    annotations = {}
    with open(ann_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            try:
                ann = json.loads(line)
                annotations[ann["filename"]] = ann
            except json.JSONDecodeError as e:
                print(f"Skipping bad line {line_num}: {e}")
                continue

    # Load class mapping (filter out id=0)
    classes_file = os.path.join(dataset_dir, "classes.json")
    with open(classes_file, "r", encoding="utf-8") as f:
        classes_map = json.load(f)
    classes_map = {int(k): v for k, v in classes_map.items() if int(k) > 0}

    # Iterate over test images
    for filename in os.listdir(test_dir):
        if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        if filename in done_files:
            continue

        img_path = os.path.join(test_dir, filename)
        summary_file = img_path.replace("/rf20vl_dataset/", "/testfinal/").split("/test/")[0] + "/summary.txt"
        with open(summary_file, "r", encoding="utf-8") as f:
            dataset_summary = f.read()

        # Build base prompt for detection
        base_prompt = f"""
        You are a dataset inspection assistant.

        Task:
        - Carefully read and integrate both the dataset README and the detection guidance summary.
        - Depending on dataset complexity, choose the correct output mode.

        Mode A (detection mode):
        - Identify all objects corresponding to dataset-defined classes.
        - Each object must have one bounding box.
        - Bounding box style should follow summary preferences.
        - Output bounding boxes as relative ratios (0–1), precision: 3 decimals.
        - Output category as integer id.
        - STRICTLY output JSON only:
        [
          {{
            "category_id": int,
            "bbox": [x_min, y_min, x_max, y_max]
          }}
        ]

        Mode B (phrase mode):
        - From candidate boxes, keep only one per object (apply NMS).
        - Remove redundant/incorrect boxes.
        - Assign correct category_id.
        - STRICTLY output JSON only:
        {{
          "image_id": <image_id>,
          "instances": [
            {{
              "cand_id": int,
              "category_id": int
            }}
          ]
        }}

        Decision rule:
        - Use Mode A for professional detection datasets.
        - Use Mode B for general scene datasets.

        Dataset introduction:
        {readme_text}

        Dataset detection guidance summary:
        {dataset_summary}

        Classes mapping (id -> name):
        {json.dumps(classes_map, ensure_ascii=False)}
        """

        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        # Run detection model
        rois = run_model(img_path, base_prompt, h, w)

        # Reflection step: filter ROIs
        anno = reflect(img_path, rois, dataset_summary, readme_text, classes_map)

        # Save JSON results
        json_out_path = os.path.join(out_root, f"{filename}_results.json")
        with open(json_out_path, "w", encoding="utf-8") as f:
            json.dump(anno, f, ensure_ascii=False, indent=2)

        done_files.add(filename)
        save_progress(done_files)
        print(f"Processed {filename}, results saved.")

# === Main loop over datasets ===
root_dir = "rf20vl_dataset"
for subdir in os.listdir(root_dir):
    dataset_dir = os.path.join(root_dir, subdir)
    if not os.path.isdir(dataset_dir):
        continue
    readme_file = os.path.join(dataset_dir, "README.dataset.txt")
    test_dir = os.path.join(dataset_dir, "test")
    if os.path.exists(readme_file) and os.path.isdir(test_dir):
        print(f"Processing dataset: {dataset_dir}")
        try:
            process_dataset(dataset_dir)
        except Exception as e:
            print(f"Error processing {dataset_dir}: {e}")

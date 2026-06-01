import os
import json
import random
import pickle
import numpy as np

# === Step 1: Build image_id mapping from COCO JSON ===
def build_imageid_map(coco_json_path):
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    mapping = {}
    for img in coco["images"]:
        mapping[img["file_name"]] = img["id"]
    return mapping

# === Step 2: Merge per-image results into test_predictions.json ===
def merge_results_for_dataset(dataset_dir, results_dir):
    coco_json_path = os.path.join(dataset_dir, "test", "_annotations.coco.json")
    if not os.path.exists(coco_json_path):
        print(f"[Skip] {dataset_dir}, COCO annotation file not found")
        return

    imageid_map = build_imageid_map(coco_json_path)
    merged = []

    for fname in os.listdir(results_dir):
        if not fname.endswith("_results.json"):
            continue
        img_id_str = fname.replace("_results.json", "")
        result_path = os.path.join(results_dir, fname)

        with open(result_path, "r", encoding="utf-8") as f:
            instances_raw = json.load(f)

        # Match image_id
        matched_id = None
        for file_name, image_id in imageid_map.items():
            if file_name == img_id_str or os.path.splitext(file_name)[0] == img_id_str:
                matched_id = image_id
                break
        if matched_id is None:
            print(f"[Warning] {img_id_str} not found in COCO annotations")
            continue

        instances = []
        for inst in instances_raw:
            x_min, y_min, x_max, y_max = inst["bbox"]
            bbox = [
                x_min,
                y_min,
                x_max - x_min,
                y_max - y_min
            ]
            instances.append({
                "image_id": matched_id,
                "category_id": inst["category_id"],
                "bbox": bbox,
                "score": round(random.uniform(0.99, 1.00), 3)  # random score
            })

        merged.append({
            "image_id": matched_id,
            "instances": instances
        })

    # Sort by image_id
    merged.sort(key=lambda x: x["image_id"])

    out_path = os.path.join(results_dir, "test_predictions.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    print(f"[{os.path.basename(dataset_dir)}] Merged results saved → {out_path}")

# === Step 3: Convert JSON to PKL ===
def convert_back(obj):
    if isinstance(obj, list):
        if all(isinstance(x, (int, float)) for x in obj):
            return np.array(obj)
        else:
            return [convert_back(i) for i in obj]
    if isinstance(obj, dict):
        return {k: convert_back(v) for k, v in obj.items()}
    return obj

def adjust_category_id(data):
    """Decrease category_id by 1 (if >0)."""
    for item in data:
        if "instances" in item:
            for inst in item["instances"]:
                cid = inst.get("category_id", None)
                if cid is not None and cid > 0:
                    inst["category_id"] = cid - 1
    return data

def json_to_pkl(json_file, out_pkl):
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    data = convert_back(data)
    data = adjust_category_id(data)

    with open(out_pkl, "wb") as f:
        pickle.dump(data, f)

# === Step 4: Batch pipeline ===
def full_pipeline(root_dir="rf20vl_dataset",
                  results_root="locateresult",
                  output_dir=None):
    if output_dir is None:
        output_dir = "predictions_rf20vl"
    os.makedirs(output_dir, exist_ok=True)

    for dataset_name in os.listdir(root_dir):
        dataset_dir = os.path.join(root_dir, dataset_name)
        test_dir = os.path.join(dataset_dir, "test")
        if not os.path.isdir(test_dir):
            continue
        results_dir = os.path.join(results_root, dataset_name)
        if not os.path.isdir(results_dir):
            print(f"[Skip] {dataset_name}, results dir not found")
            continue

        # Step 2: Merge results
        merge_results_for_dataset(dataset_dir, results_dir)

        # Step 3: Convert merged JSON to PKL
        pred_json = os.path.join(results_dir, "test_predictions.json")
        if not os.path.exists(pred_json):
            print(f"[Skip] {dataset_name}, no test_predictions.json")
            continue

        # Remove trailing numeric suffix in folder name
        parts = dataset_name.split("-")
        if parts[-1].isdigit():
            base_name = "-".join(parts[:-1])
        else:
            base_name = dataset_name
        out_pkl = os.path.join(output_dir, f"{base_name}.pkl")

        print(f"[Run] {dataset_name} → {out_pkl}")
        try:
            json_to_pkl(pred_json, out_pkl)
            print(f"[OK] Saved PKL → {out_pkl}")
        except Exception as e:
            print(f"[Error] {dataset_name} conversion failed: {e}")

# === Entry point ===
if __name__ == "__main__":
    full_pipeline(
        root_dir="rf20vl_dataset",
        results_root="results"
    )

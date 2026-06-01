import os
import base64
import json
from openai import OpenAI

client = OpenAI(
    api_key="sk-",  # Replace with your API key
    base_url="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
)

# Root directory of the original dataset
root_dir = "rf20vl_dataset"
# Output root directory (you can change this to your desired path)
output_root = "results"

# Ensure the output root directory exists
os.makedirs(output_root, exist_ok=True)

for dataset_name in os.listdir(root_dir):
    dataset_path = os.path.join(root_dir, dataset_name)
    if not os.path.isdir(dataset_path):
        continue

    readme_file = os.path.join(dataset_path, "README.dataset.txt")
    train_dir = os.path.join(dataset_path, "train")
    ann_file = os.path.join(train_dir, "_annotations.ovdg.jsonl")

    # Check if required files exist
    if not (os.path.exists(readme_file) and os.path.exists(train_dir) and os.path.exists(ann_file)):
        print(f"Skipping {dataset_name}, missing required files")
        continue

    # Read README file
    with open(readme_file, "r", encoding="utf-8") as f:
        readme_text = f.read()

    # Base Prompt
    base_prompt = f"""
    You are a data understanding and annotation assistant. 
    Your task is to analyze the following image together with the dataset README and the provided annotations. 
    Note that the bounding box values represent relative width and height ratios, not pixel coordinates. 
    Write a descriptive paragraph that explains the characteristics of the image and the annotated objects. 
    Focus only on WHY the positive samples have been annotated, and DO NOT discuss why negative samples were not annotated.
    Describe HOW the bounding box has been drawn around each annotated object — its style, relative size, and position.
    The annotations are not exhaustive, do not mention or describe any unannotated or indistinct objects. Only describe annotated objects.

    Dataset introduction:
    {readme_text}
    """

    # Read annotation file
    annotations = {}

    with open(ann_file, "r", encoding="utf-8") as f:
        for line in f:
            ann = json.loads(line)
            width = ann["width"]
            height = ann["height"]

            # Convert each bounding box to ratio coordinates
            for inst in ann.get("detection", {}).get("instances", []):
                x_min, y_min, x_max, y_max = inst["bbox"]
                # Convert to relative coordinates
                x_min_ratio = float(f"{x_min / width:.3g}")
                y_min_ratio = float(f"{y_min / height:.3g}")
                x_max_ratio = float(f"{x_max / width:.3g}")
                y_max_ratio = float(f"{y_max / height:.3g}")
                inst["bbox"] = [x_min_ratio, y_min_ratio, x_max_ratio, y_max_ratio]

            # Save the converted JSON line
            annotations[ann["filename"]] = json.dumps(ann, ensure_ascii=False)

    # Output folder (create corresponding subfolder under output_root)
    dataset_output_dir = os.path.join(output_root, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)
    output_file = os.path.join(dataset_output_dir, "scene_understanding.jsonl")

    with open(output_file, "w", encoding="utf-8") as out_f:
        for filename in os.listdir(train_dir):
            if filename.endswith(".jpg"):
                img_path = os.path.join(train_dir, filename)
                with open(img_path, "rb") as f:
                    img_base64 = base64.b64encode(f.read()).decode("utf-8")

                ann_line = annotations.get(filename, "")

                # Construct Prompt
                prompt_text = f"{base_prompt}\n\nImage: {filename}\nAnnotation:\n{ann_line}"

                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
                    ]
                }]

                completion = client.chat.completions.create(
                    model="kimi-k2.6",
                    messages=messages,
                    extra_body={"enable_thinking": False},
                    stream=False
                )

                output_text = completion.choices[0].message.content.strip()
                print(f"[{dataset_name}] Scene understanding for {filename}:\n{output_text}\n")

                # Save to file
                out_f.write(json.dumps({
                    "filename": filename,
                    "scene_understanding": output_text
                }, ensure_ascii=False) + "\n")

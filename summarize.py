import os
import json
from openai import OpenAI

client = OpenAI(
    api_key="sk-...",  # Replace with your API key
    base_url="https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
)

# Input root directory: previously generated result folder
input_root = "results"
# Original dataset root directory (used to read README)
dataset_root = "rf20vl_dataset"
# Output root directory: summarized results
output_root = "results"
os.makedirs(output_root, exist_ok=True)

for dataset_name in os.listdir(input_root):
    dataset_dir = os.path.join(input_root, dataset_name)
    if not os.path.isdir(dataset_dir):
        continue

    input_file = os.path.join(dataset_dir, "scene_understanding.jsonl")
    readme_file = os.path.join(dataset_root, dataset_name, "README.dataset.txt")

    # Check required files
    if not (os.path.exists(input_file) and os.path.exists(readme_file)):
        print(f"Skipping {dataset_name}, missing scene_understanding.jsonl or README.dataset.txt")
        continue

    # Read README
    with open(readme_file, "r", encoding="utf-8") as f:
        readme_text = f.read()

    # Read all scene understanding sentences
    sentences = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            sentences.append(data["scene_understanding"])

    # Construct Prompt
    prompt_text = f"""
    You are a data understanding assistant.  
    Your task is to analyze the dataset README together with the Scene understandings JSON files.  
    Note that the bounding box values represent relative width and height ratios, not pixel coordinates.  

    Write a structured summary that explains:  
    1. The overall scene patterns and environmental characteristics represented in the dataset.  
    2. The annotation rationale for each object category — why these positive samples have been annotated.  
    3. The annotation habits and conventions observed — how bounding boxes are typically drawn (style, relative size, position, coverage).  

    Important constraints:  
    - Focus only on positive samples. Do not discuss negative samples or unannotated objects, since the training set is not exhaustively annotated.  
    - Summarize dataset-wide rules and tendencies, not just single-image details.  
    - Provide clear, concise descriptions that can guide subsequent detection models.  

    Input content:  
    Dataset introduction: {readme_text}  
    Scene understandings: {json.dumps(sentences, ensure_ascii=False, indent=2)}
    """

    messages = [{
        "role": "user",
        "content": [{"type": "text", "text": prompt_text}]
    }]

    completion = client.chat.completions.create(
        model="kimi-k2.6",  # You can replace with another available model
        messages=messages,
        extra_body={"enable_thinking": True},
        stream=False
    )

    summary_text = completion.choices[0].message.content.strip()
    print(f"[{dataset_name}] Summary:\n{summary_text}\n")

    # Save summary to file
    output_file = os.path.join(output_root, f"{dataset_name}/summary.txt")
    with open(output_file, "w", encoding="utf-8") as out_f:
        out_f.write(summary_text)

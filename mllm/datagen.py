import json
import os
from datasets import Dataset, DatasetDict, Sequence
from datasets import Image as ImageData
from PIL import Image


def generate_sharegpt_rl(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for sample in data:
        messages = sample["messages"]
        images = sample.get("images", [])

        if len(messages) < 2 or len(images) == 0:
            continue

        user_msg = messages[0]["content"]
        assistant_msg = messages[1]["content"]
        
        img_path = images[0]  # direct string path
        if not os.path.exists(img_path):
            continue  

        yield {
            "images": [img_path],  # path only
            "problem": user_msg,
            "answer": assistant_msg,
        }



def build_dataset(root_dir):
    splits = {}

    for split in ["train", "valid", "test"]:
        split_path = os.path.join(root_dir, split, "by_class_label_only.json")
        if not os.path.exists(split_path):
            continue

        ds = Dataset.from_generator(
            generate_sharegpt_rl,
            gen_kwargs={"json_path": split_path},
        ).cast_column("images", Sequence(ImageData()))

        splits[split] = ds

    return DatasetDict(splits)


def main():
    root = "/home/npalghat/LLaMA-Factory/rf20vl_sharegpt4v/sharegpt4v_datasets_full/actions"
    
    
    
    print("Root exists?", os.path.exists(root))
    print("Root contents:", os.listdir(root) if os.path.exists(root) else "MISSING")

    dataset = build_dataset(root)

    # ---- Save each split as JSONL for VERL ----
    out_dir = "./sharegpt4v_rl_full"
    os.makedirs(out_dir, exist_ok=True)

    for split_name, ds in dataset.items():
        out_path = os.path.join(out_dir, f"{split_name}.jsonl")
        print(f"Saving {split_name} to {out_path} ...")
        ds.to_json(out_path, orient="records", lines=True)

    print("Done! Dataset ready for VERL training.")
    
    dataset.push_to_hub(
    "aicognition/sharegpt4v_rl", 
    private=True  # makes it private
)



if __name__ == "__main__":
    main()

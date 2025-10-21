# scripts/download_xlam.py

from datasets import load_dataset
from pathlib import Path
out = Path("data/raw/xlam_fc_60k"); out.mkdir(parents=True, exist_ok=True)
ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")  # gated; must accept terms
ds.to_json(out / "train.jsonl", lines=True, orient="records", force_ascii=False)
print("xLAM rows:", len(ds))

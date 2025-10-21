from pathlib import Path
import json, itertools

raw = Path("data/raw/xlam_fc_60k/train.jsonl")
assert raw.exists(), f"Missing file: {raw}"

def show(ex, idx):
    print(f"\n--- ROW {idx} ---")
    print("Top-level keys:", list(ex.keys()))
    # common nests we care about
    for k in ("tools","functions","function_schemas","tool_schemas","tool_schema","function_schema","schema","assistant","response","messages","tool_calls","function_call"):
        if k in ex:
            v = ex[k]
            t = type(v).__name__
            print(f"  {k}: {t}")
            if isinstance(v, list) and v and isinstance(v[0], dict):
                print(f"    [{k}[0] keys]:", list(v[0].keys()))
            if isinstance(v, dict):
                print(f"    {k}.keys():", list(v.keys()))

with raw.open() as f:
    for i, line in zip(range(3), f):   # first 3 rows
        ex = json.loads(line)
        show(ex, i)

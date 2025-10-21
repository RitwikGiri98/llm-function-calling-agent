#!/usr/bin/env python3
"""
Loosen tool JSON Schemas to match observed variability:
- Remove 'required' lists (make all fields optional).
- For every property with type 'array', widen items.type to accept common types.
- For any property with 'type' a single string, allow common unions when needed.
Applies in-place to: all_unified + train/dev/test (backs up to .bak3).
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List
import orjson

FILES = [
    "data/processed/all_unified.jsonl",
    "data/processed/train.jsonl",
    "data/processed/dev.jsonl",
    "data/processed/test.jsonl",
]

WIDE_ITEM_TYPES = ["string","integer","number","boolean","object","array","null"]

def read_jsonl(p: Path):
    with p.open("rb") as f:
        for line in f:
            line = line.strip()
            if line:
                yield orjson.loads(line)

def write_jsonl(p: Path, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        for r in rows:
            f.write(orjson.dumps(r)); f.write(b"\n")

def as_union(t):
    if isinstance(t, list): return t
    if isinstance(t, str): return [t]
    return ["string"]

def loosen_properties(props: Dict[str, Any]):
    for name, spec in list(props.items()):
        if not isinstance(spec, dict):
            continue
        # Widen single primitive types a bit (string stays, but we tolerate numbers)
        if "type" in spec:
            t = as_union(spec["type"])
            # If only "string", allow number & integer too (common xLAM issue)
            if t == ["string"]:
                spec["type"] = ["string","integer","number"]
            elif "array" in t and "items" in spec and isinstance(spec["items"], dict):
                # widen array item types
                it = spec["items"].get("type")
                if isinstance(it, str):
                    spec["items"]["type"] = list({it, *WIDE_ITEM_TYPES})
                elif isinstance(it, list):
                    spec["items"]["type"] = list({*it, *WIDE_ITEM_TYPES})
                else:
                    spec["items"]["type"] = WIDE_ITEM_TYPES[:]
            elif "array" in t and "items" not in spec:
                spec["items"] = {"type": WIDE_ITEM_TYPES[:]}
        # If nested object with properties, recurse
        if spec.get("type") == "object" and isinstance(spec.get("properties"), dict):
            # drop required in nested objects too
            if "required" in spec:
                spec.pop("required", None)
            loosen_properties(spec["properties"])

def loosen_tool_schema(params: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(params, dict):
        return {"type": "object", "properties": {}}
    # Ensure object schema
    if params.get("type") != "object" or not isinstance(params.get("properties"), dict):
        return {"type": "object", "properties": {}}
    # Drop required keys (too many false negatives in xLAM)
    params.pop("required", None)
    loosen_properties(params["properties"])
    return params

def process_file(p: Path):
    if not p.exists():
        print(f"[skip] {p} not found"); return
    # backup
    p.with_suffix(p.suffix + ".bak3").write_bytes(p.read_bytes())
    out = []
    changed = 0
    for ex in read_jsonl(p):
        tools = ex.get("tools")
        if isinstance(tools, list):
            new_tools = []
            modified = False
            for t in tools:
                if not isinstance(t, dict): continue
                nt = dict(t)
                nt["parameters"] = loosen_tool_schema(t.get("parameters", {}))
                if orjson.dumps(nt) != orjson.dumps(t):
                    modified = True
                new_tools.append(nt)
            ex["tools"] = new_tools
            if modified: changed += 1
        out.append(ex)
    write_jsonl(p, out)
    print(f"Loosened {p}: modified {changed} examples. Backup → {p}.bak3")

def main():
    for f in FILES:
        process_file(Path(f))
    print("Done. Now run: python3 scripts/validate_jsonl.py --strict-formats")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Auto-align tool JSON Schemas to observed argument types in the dataset.

Why: Many xLAM tools mark numeric/array fields as "string". This script scans each example:
- For each assistant.tool_calls[].arguments key, detect the Python/JSON type actually used.
- If the tool schema says a different type, *widen* it to a union, e.g. "string" -> ["string","integer"].
- If we observe a list, set type to ["string","array"] (if it was "string") and infer items.type from elements.
- We keep existing enums/format/default/etc. intact.

Applies in-place to:
  data/processed/all_unified.jsonl
  data/processed/train.jsonl
  data/processed/dev.jsonl
  data/processed/test.jsonl
(Backups with .bak are created)

Usage:
  python3 scripts/auto_align_schema_to_args.py
"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Set
import orjson
import copy

FILES = [
    "data/processed/all_unified.jsonl",
    "data/processed/train.jsonl",
    "data/processed/dev.jsonl",
    "data/processed/test.jsonl",
]

JSON_TYPE_MAP = {
    str: "string",
    bool: "boolean",
    int: "integer",
    float: "number",
    list: "array",
    dict: "object",
    type(None): "null",
}

def read_jsonl(path: Path):
    with path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield orjson.loads(line)

def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for r in rows:
            f.write(orjson.dumps(r)); f.write(b"\n")

def to_js_type(val: Any) -> str:
    return JSON_TYPE_MAP.get(type(val), "string")

def union_type(existing: Any, added: str) -> Any:
    """Return a valid JSON Schema 'type' (string or list) that includes 'added'."""
    if existing is None:
        return added
    if isinstance(existing, str):
        return existing if existing == added else [existing, added]
    if isinstance(existing, list):
        return existing if added in existing else existing + [added]
    # Unknown shape → fallback to union with new
    return [added]

def infer_items_type(lst: List[Any]) -> str:
    if not lst:
        return "string"
    # choose the most common atomic type among first ~10
    import collections
    c = collections.Counter(to_js_type(x) for x in lst[:10])
    # prefer integer/number/boolean over string if present
    for pref in ("integer","number","boolean","string","object","array","null"):
        if pref in c:
            return pref
    return "string"

def align_schema_with_args(tools: List[Dict[str,Any]], calls: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    """Given the tools list and the observed calls, widen parameter types to include observed types."""
    if not isinstance(tools, list) or not isinstance(calls, list):
        return tools

    # map tool_name -> tool schema dict
    tmap = {t.get("name"): t for t in tools if isinstance(t, dict) and t.get("name")}
    changed = False

    for call in calls:
        name = (call or {}).get("name")
        args = (call or {}).get("arguments", {})
        if not isinstance(name, str) or not isinstance(args, dict):
            continue
        tool = tmap.get(name)
        if not tool:
            continue
        params = tool.get("parameters")
        if not isinstance(params, dict):
            continue
        # Expect object schema with properties
        if params.get("type") != "object" or not isinstance(params.get("properties"), dict):
            continue

        props = params["properties"]
        for k, v in args.items():
            # Ensure the property exists; if not, create it permissively
            ps = props.get(k)
            if not isinstance(ps, dict):
                ps = props[k] = {"type": to_js_type(v)}

            observed = to_js_type(v)
            current = ps.get("type")

            # If observed is array, make sure 'items' is defined/inferred
            if observed == "array" and isinstance(v, list):
                # widen type
                ps["type"] = union_type(current, "array")
                # infer items type (preserve existing items info if present)
                items = ps.get("items")
                if not isinstance(items, dict) or "type" not in items:
                    ps["items"] = {"type": infer_items_type(v)}
                changed = True
                continue

            # If observed is integer but schema has number (or vice versa), allow both
            if observed == "integer" and current == "number":
                # already compatible, keep number
                continue
            if observed == "number" and current == "integer":
                ps["type"] = union_type(current, "number")
                changed = True
                continue

            # Otherwise widen to include observed
            if isinstance(current, (str, list)):
                before = copy.deepcopy(current)
                ps["type"] = union_type(current, observed)
                if ps["type"] != before:
                    changed = True
            else:
                ps["type"] = observed
                changed = True

    # Return possibly modified tools
    return tools

def process_file(path: Path):
    if not path.exists():
        print(f"[skip] not found: {path}")
        return
    # backup
    bak = path.with_suffix(path.suffix + ".bak2")
    bak.write_bytes(path.read_bytes())

    out_rows = []
    read = 0
    changed_ct = 0
    for ex in read_jsonl(path):
        read += 1
        tools = ex.get("tools")
        calls = (ex.get("assistant") or {}).get("tool_calls") or []
        if isinstance(tools, list) and calls:
            old_tools = orjson.dumps(tools)
            new_tools = align_schema_with_args(tools, calls)
            ex["tools"] = new_tools
            if orjson.dumps(new_tools) != old_tools:
                changed_ct += 1
        out_rows.append(ex)
    write_jsonl(path, out_rows)
    print(f"Aligned {path}: changed {changed_ct}/{read} examples. Backup → {bak}")

def main():
    for f in FILES:
        process_file(Path(f))
    print("Done. Now re-run: python3 scripts/validate_jsonl.py --strict-formats")

if __name__ == "__main__":
    main()

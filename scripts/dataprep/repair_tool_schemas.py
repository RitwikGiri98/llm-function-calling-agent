#!/usr/bin/env python3
"""
Repair non-JSON-Schema tool `parameters` to valid JSON Schema.

- Many xLAM rows store parameters like:
    {"arg1": {"type": "str", "description": "...", "default": "x"}, "arg2": {"type": "int"}}
  This script converts to:
    {
      "type": "object",
      "properties": {
        "arg1": {"type": "string", "description": "...", "default": "x"},
        "arg2": {"type": "integer"}
      },
      "required": ["arg2"]
    }

- Handles arrays (list/array), enums/choices, formats (date-time/email), and booleans/numbers.
- Overwrites the given files (backups with ".bak" are created).

Usage:
  python3 scripts/repair_tool_schemas.py
  # or specify files:
  python3 scripts/repair_tool_schemas.py --files data/processed/train.jsonl data/processed/dev.jsonl
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import orjson

DEFAULT_FILES = [
    "data/processed/all_unified.jsonl",
    "data/processed/train.jsonl",
    "data/processed/dev.jsonl",
    "data/processed/test.jsonl",
]

TYPE_MAP = {
    "str": "string",
    "string": "string",
    "text": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "array": "array",
    "list": "array",
}

def jsonl_iter(path: Path):
    with path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield orjson.loads(line)

def jsonl_write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for r in rows:
            f.write(orjson.dumps(r))
            f.write(b"\n")

def to_json_schema_for_arg(arg_spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a single arg spec like {"type":"str","description":"...","default": "...", "enum":[...], "choices":[...]}
    into a valid JSON Schema for that property.
    """
    if not isinstance(arg_spec, dict):
        return {"type": "string"}  # safest fallback

    t_raw = str(arg_spec.get("type") or "").strip().lower()
    js_type = TYPE_MAP.get(t_raw, None)

    # array handling
    if js_type == "array":
        # infer items type
        item_t_raw = str(arg_spec.get("items_type") or arg_spec.get("items") or "").strip().lower()
        item_type = TYPE_MAP.get(item_t_raw, "string")
        items_schema = {"type": item_type}
        out = {"type": "array", "items": items_schema}
    else:
        out = {"type": js_type or "string"}

    # description/default
    if "description" in arg_spec and isinstance(arg_spec["description"], str):
        out["description"] = arg_spec["description"]
    if "default" in arg_spec:
        out["default"] = arg_spec["default"]

    # enum/choices
    enum_vals = None
    if isinstance(arg_spec.get("enum"), list):
        enum_vals = arg_spec["enum"]
    elif isinstance(arg_spec.get("choices"), list):
        enum_vals = arg_spec["choices"]
    if enum_vals:
        out["enum"] = enum_vals

    # formats
    fmt = arg_spec.get("format")
    if isinstance(fmt, str) and fmt in {"date-time", "email"}:
        out["format"] = fmt

    return out

def looks_like_flat_arg_map(params: Any) -> bool:
    """
    Heuristic: xLAM stores parameters as a map of arg -> spec dict.
    Example: {"arg1": {"type":"str"}, "arg2": {"type":"int"}}
    """
    if not isinstance(params, dict):
        return False
    # if it already looks like JSON Schema with "type":"object"/"properties", don't touch
    if params.get("type") == "object" and isinstance(params.get("properties"), dict):
        return False
    # otherwise if values are dicts with "type" or "description", treat as flat arg map
    vals = list(params.values())
    return len(vals) > 0 and all(isinstance(v, dict) for v in vals)

def repair_parameters(params: Any) -> Any:
    """
    Convert a "flat" arg map to JSON Schema object.
    Leave already-valid JSON Schemas untouched.
    """
    if params is None:
        return {"type": "object", "properties": {}}

    if looks_like_flat_arg_map(params):
        properties: Dict[str, Any] = {}
        required: List[str] = []
        for arg_name, spec in params.items():
            prop_schema = to_json_schema_for_arg(spec)
            properties[arg_name] = prop_schema
            # if no default, consider it required
            if not ("default" in spec):
                required.append(arg_name)
        schema: Dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = sorted(required)
        return schema

    # If it's already a JSON Schema-like object, return as-is
    if isinstance(params, dict) and "type" in params:
        return params

    # fallback: wrap unknown shapes
    return {"type": "object", "properties": {}}

def repair_example(ex: Dict[str, Any]) -> Dict[str, Any]:
    tools = ex.get("tools")
    if isinstance(tools, list):
        new_tools = []
        for t in tools:
            if not isinstance(t, dict):
                continue
            new_t = dict(t)
            new_t["parameters"] = repair_parameters(t.get("parameters"))
            new_tools.append(new_t)
        ex["tools"] = new_tools
    return ex

def process_file(path: Path) -> Dict[str, int]:
    if not path.exists():
        return {"read": 0, "written": 0}
    backup = path.with_suffix(path.suffix + ".bak")
    backup.write_bytes(path.read_bytes())  # simple backup

    read = 0
    written = 0
    out_rows = []
    for ex in jsonl_iter(path):
        read += 1
        out_rows.append(repair_example(ex))
    jsonl_write(path, out_rows)
    written = read
    return {"read": read, "written": written}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", default=DEFAULT_FILES,
                    help="JSONL files to repair in-place (default: all_unified + splits).")
    args = ap.parse_args()

    files = [Path(f) for f in args.files]
    for f in files:
        stats = process_file(f)
        print(f"Repaired {f}: {stats['written']}/{stats['read']} rows. Backup → {f}.bak")

    print("Done. You can now re-run the validator.")

if __name__ == "__main__":
    main()

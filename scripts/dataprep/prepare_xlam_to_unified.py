# scripts/prepare_xlam_to_unified.py
from pathlib import Path
import json, orjson
from typing import Dict, Any, List, Tuple, Union

RAW = Path("data/raw/xlam_fc_60k/train.jsonl")
OUT_ALL = Path("data/processed/all_unified.jsonl")

SYSTEM_PROMPT = (
  "You are a function-calling assistant. When a tool is appropriate, "
  "return ONLY JSON of the form {\"tool_calls\": [{\"name\":..., \"arguments\":{...}}]}."
)

def _json_try_load(x):
    if isinstance(x, str):
        x = x.strip()
        # strip accidental backticks
        if x.startswith("```") and x.endswith("```"):
            x = x.strip("`")
        try:
            return json.loads(x)
        except Exception:
            return None
    return x

def parse_tools(ex: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    xLAM here has: tools: str (JSON-encoded list) → parse it.
    Expect each item to look like: { "name": str, "description": str, "parameters": { JSON Schema } }
    """
    tools_field = ex.get("tools")
    if tools_field is None:
        return []
    tools_obj = _json_try_load(tools_field)
    if isinstance(tools_obj, list):
        cleaned = []
        for t in tools_obj:
            if isinstance(t, dict) and "name" in t and "parameters" in t:
                cleaned.append(t)
        return cleaned
    # already a dict/list?
    if isinstance(tools_field, list):
        return [t for t in tools_field if isinstance(t, dict) and "name" in t and "parameters" in t]
    return []

def _normalize_call_obj(c: Any) -> Dict[str, Any] | None:
    """
    Normalize any call-like object to {"name": str, "arguments": dict}.
    Handles cases like:
      {"name": "...", "arguments": {...}}
      {"function": {"name": "...", "arguments": {...}}}
      {"tool_name": "...", "args": {...}}
      {"function_call": {"name": "...", "arguments": "...json string..."}}
    """
    if not isinstance(c, dict):
        return None
    name = c.get("name")
    args = c.get("arguments")

    if not name and isinstance(c.get("function"), dict):
        name = c["function"].get("name")
        args = c["function"].get("arguments")

    if not name and "tool_name" in c:
        name = c.get("tool_name")
        args = c.get("args") or c.get("arguments")

    if not name and isinstance(c.get("function_call"), dict):
        name = c["function_call"].get("name")
        args = c["function_call"].get("arguments")

    if isinstance(args, str):
        maybe = _json_try_load(args)
        if isinstance(maybe, dict):
            args = maybe

    if isinstance(name, str) and isinstance(args, dict):
        return {"name": name, "arguments": args}
    return None

def parse_calls_from_answers(answers: Any) -> List[Dict[str, Any]]:
    """
    xLAM 'answers' may be:
      - a JSON string
      - a dict with 'tool_calls' / 'function_call'
      - a list of call-like dicts
      - something else (in which case we return [])
    """
    # if it's a string, try to parse JSON
    answers_obj = _json_try_load(answers)

    # direct list of calls
    if isinstance(answers_obj, list):
        out = []
        for item in answers_obj:
            norm = _normalize_call_obj(item)
            if norm: out.append(norm)
        return out

    # dict with common shapes
    if isinstance(answers_obj, dict):
        # OpenAI-style
        if isinstance(answers_obj.get("tool_calls"), list):
            out = []
            for c in answers_obj["tool_calls"]:
                norm = _normalize_call_obj(c)
                if norm: out.append(norm)
            return out
        if isinstance(answers_obj.get("function_call"), dict):
            norm = _normalize_call_obj({"function_call": answers_obj["function_call"]})
            return [norm] if norm else []
        # sometimes 'answers' contains a dict with a list under some key
        for k, v in answers_obj.items():
            if isinstance(v, list):
                out = []
                for c in v:
                    norm = _normalize_call_obj(c)
                    if norm: out.append(norm)
                if out:
                    return out
            if isinstance(v, dict):
                norm = _normalize_call_obj(v)
                if norm:
                    return [norm]

    # If we reach here, we didn't recognize a structure—return empty (no-call example)
    return []

def map_row(ex: Dict[str, Any]) -> Dict[str, Any] | None:
    user = ex.get("query") or ex.get("user") or ""
    tools = parse_tools(ex)
    # If no tool schemas, we can't validate later; skip to keep quality high.
    if not tools:
        return None

    calls = []
    if "answers" in ex:
        calls = parse_calls_from_answers(ex["answers"])

    return {
        "system": SYSTEM_PROMPT,
        "user": user,
        "tools": tools,
        "assistant": {"tool_calls": calls},
        "meta": {"source": "xlam", "id": ex.get("id")},
    }

def run():
    OUT_ALL.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    dropped = 0

    with RAW.open() as fin, OUT_ALL.open("wb") as fout:
        for line in fin:
            ex = json.loads(line)
            uni = map_row(ex)
            if not uni:
                dropped += 1
                continue
            fout.write(orjson.dumps(uni) + b"\n")
            kept += 1

    print(f"Unified written: {kept}, dropped: {dropped}, → {OUT_ALL}")

if __name__ == "__main__":
    if not RAW.exists():
        raise SystemExit(f"Missing raw file: {RAW}")
    run()

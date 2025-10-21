#!/usr/bin/env python3
"""
Validate processed SFT JSONL splits:
- For each example, find tool schemas in example["tools"] (OpenAI-style)
- Validate each assistant.tool_calls[].arguments against its tool's JSON Schema
- Summarize pass/fail per split, top error reasons, per-tool failure counts
- Write data/quality_report.md with a short report
- Exit non-zero if overall pass rate < 99% (configurable)

Expected example shape (one JSON object per line):
{
  "system": "...",
  "user": "...",
  "tools": [ { "name": "...", "description": "...",
               "parameters": { JSON Schema } }, ... ],
  "assistant": { "tool_calls": [ {"name":"...", "arguments": {...}}, ... ] },
  "meta": { "source": "xlam", "id": "..." }
}
"""

from __future__ import annotations
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Any, List, Tuple

import orjson

# Fast JSON-Schema validator (very fast, raises exceptions on failure)
try:
    import fastjsonschema
except Exception as e:
    raise SystemExit(
        "fastjsonschema is required.\n"
        "Install with: python3 -m pip install fastjsonschema"
    ) from e


# ---------- Format helpers (email / date-time light checks) ----------

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

def _is_email(x: Any) -> bool:
    if isinstance(x, str):
        return bool(_EMAIL_RE.match(x.strip()))
    return False

def _is_iso_datetime(s: Any) -> bool:
    # Light ISO-8601 acceptance: 'YYYY-MM-DDTHH:MM:SS[.fff][Z|±HH:MM]'
    if not isinstance(s, str):
        return False
    # Accept 'Z' or timezone offsets, optional subseconds
    pat = re.compile(
        r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
        r"(?:\.\d{1,6})?"
        r"(?:Z|[+-]\d{2}:\d{2})?$"
    )
    return bool(pat.match(s.strip()))

def _validate_custom_formats(args: Dict[str, Any], schema: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Additional lightweight checks for fields with "format": "email" or "date-time".
    Returns (ok, reason_if_fail).
    """
    params = (schema or {}).get("parameters", {})
    props = params.get("properties", {})
    for k, spec in props.items():
        if k not in args:
            continue
        fmt = spec.get("format")
        if not fmt:
            continue
        val = args[k]
        if fmt == "email":
            if isinstance(val, list):
                # if array of emails
                for v in val:
                    if not _is_email(v):
                        return False, f"format email fail: {k}='{v}'"
            else:
                if not _is_email(val):
                    return False, f"format email fail: {k}='{val}'"
        elif fmt == "date-time":
            if not isinstance(val, str) or not _is_iso_datetime(val):
                return False, f"format date-time fail: {k}='{val}'"
    return True, ""
    

# ---------- IO ----------

def read_jsonl(path: Path):
    with path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield orjson.loads(line)

def fmt_pct(x: float) -> str:
    return f"{x*100:.2f}%"

# ---------- Core validation ----------

def validate_file(path: Path, strict_formats: bool = True) -> Dict[str, Any]:
    """
    Validate one split file. Returns a dict with summary stats.
    A sample 'passes' if ALL of its tool_calls validate against their schemas.

    strict_formats=True enables extra email/date-time checks.
    """
    total_examples = 0
    example_pass = 0
    example_fail = 0

    total_calls = 0
    call_pass = 0
    call_fail = 0

    # Caches to speed up repeated schema compilations
    validator_cache: Dict[str, Any] = {}

    # Error analytics
    reason_counter = Counter()
    per_tool_fail = Counter()

    for ex in read_jsonl(path):
        total_examples += 1
        tools = ex.get("tools") or []
        tool_map = {}
        for t in tools:
            if not isinstance(t, dict):
                continue
            name = t.get("name")
            params = (t.get("parameters") or {})
            if isinstance(name, str) and isinstance(params, dict):
                tool_map[name] = t

        calls = (ex.get("assistant") or {}).get("tool_calls") or []
        if not isinstance(calls, list):
            calls = []

        sample_ok = True

        for call in calls:
            total_calls += 1
            if not isinstance(call, dict):
                call_fail += 1
                sample_ok = False
                reason_counter["malformed_call_object"] += 1
                continue

            name = call.get("name")
            args = call.get("arguments")
            if not isinstance(name, str):
                call_fail += 1
                sample_ok = False
                reason_counter["missing_tool_name"] += 1
                continue
            if not isinstance(args, dict):
                call_fail += 1
                sample_ok = False
                reason_counter["arguments_not_object"] += 1
                per_tool_fail[name] += 1
                continue

            schema = tool_map.get(name)
            if not schema:
                call_fail += 1
                sample_ok = False
                reason_counter["missing_tool_schema"] += 1
                per_tool_fail[name] += 1
                continue

            # Compile (or reuse) validator for this tool's parameters
            key = orjson.dumps(schema.get("parameters", {}))
            if key not in validator_cache:
                try:
                    validator_cache[key] = fastjsonschema.compile(schema.get("parameters", {}))
                except Exception as e:
                    # parameters schema itself malformed
                    call_fail += 1
                    sample_ok = False
                    reason_counter["bad_parameters_schema"] += 1
                    per_tool_fail[name] += 1
                    continue

            # Run JSON Schema validation
            try:
                validator_cache[key](args)
            except Exception as e:
                call_fail += 1
                sample_ok = False
                # Normalize fastjsonschema message (shorten a bit)
                msg = str(e)
                msg = msg.split("\n", 1)[0]
                reason_counter[f"schema_fail: {msg}"] += 1
                per_tool_fail[name] += 1
                continue

            # Optional: extra checks for format hints (email/date-time)
            if strict_formats:
                ok, reason = _validate_custom_formats(args, schema)
                if not ok:
                    call_fail += 1
                    sample_ok = False
                    reason_counter[reason] += 1
                    per_tool_fail[name] += 1
                    continue

            # If we got here, this call is valid
            call_pass += 1

        if sample_ok:
            example_pass += 1
        else:
            example_fail += 1

    # Summaries
    ex_pass_rate = example_pass / max(1, total_examples)
    call_pass_rate = call_pass / max(1, total_calls)

    # Build result dict
    result = {
        "file": str(path),
        "examples": {
            "total": total_examples,
            "passed": example_pass,
            "failed": example_fail,
            "pass_rate": ex_pass_rate,
        },
        "calls": {
            "total": total_calls,
            "passed": call_pass,
            "failed": call_fail,
            "pass_rate": call_pass_rate,
        },
        "top_errors": reason_counter.most_common(15),
        "per_tool_fail_top": per_tool_fail.most_common(15),
    }
    return result


def write_quality_report(out_path: Path, results: List[Dict[str, Any]]):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# Data Quality Report\n")
    lines.append("This report summarizes schema/argument validation for processed splits.\n")
    for r in results:
        lines.append(f"## {Path(r['file']).name}\n")
        ex = r["examples"]; calls = r["calls"]
        lines.append(f"- **Examples**: {ex['passed']}/{ex['total']} passed "
                     f"({fmt_pct(ex['pass_rate'])})")
        lines.append(f"- **Calls**: {calls['passed']}/{calls['total']} passed "
                     f"({fmt_pct(calls['pass_rate'])})\n")
        if r["top_errors"]:
            lines.append("**Top error reasons (truncated):**")
            for k, v in r["top_errors"]:
                lines.append(f"- {k}: {v}")
            lines.append("")
        if r["per_tool_fail_top"]:
            lines.append("**Top failing tools (by count, truncated):**")
            for k, v in r["per_tool_fail_top"]:
                lines.append(f"- {k}: {v}")
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------- CLI ----------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--files",
        nargs="*",
        default=[
            "data/processed/train.jsonl",
            "data/processed/dev.jsonl",
            "data/processed/test.jsonl",
        ],
        help="Split files to validate (JSONL). Default: train/dev/test in data/processed/",
    )
    p.add_argument(
        "--strict-formats",
        action="store_true",
        help="Enable extra checks for email/date-time formats (recommended).",
    )
    p.add_argument(
        "--min-pass-rate",
        type=float,
        default=0.99,
        help="Minimum required example-level pass rate to exit with 0 (default: 0.99).",
    )
    p.add_argument(
        "--report",
        type=str,
        default="data/quality_report.md",
        help="Where to write a human-readable summary report.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    files = [Path(f) for f in args.files]
    results = []
    overall_ok = True

    for f in files:
        if not f.exists():
            print(f"[WARN] File not found, skipping: {f}")
            continue
        r = validate_file(f, strict_formats=args.strict_formats)
        results.append(r)
        ex = r["examples"]
        calls = r["calls"]
        print(f"\n=== {f} ===")
        print(f"Examples: {ex['passed']}/{ex['total']} passed ({fmt_pct(ex['pass_rate'])})")
        print(f"Calls:    {calls['passed']}/{calls['total']} passed ({fmt_pct(calls['pass_rate'])})")
        if r["top_errors"]:
            print("Top errors:")
            for k, v in r["top_errors"][:10]:
                print(f"  - {k}: {v}")
        if ex["pass_rate"] < args.min_pass_rate:
            overall_ok = False

    # Write report
    if results:
        write_quality_report(Path(args.report), results)
        print(f"\nWrote quality report → {args.report}")

    if not results:
        print("\nNo files validated (nothing matched --files).")
        raise SystemExit(1)

    if not overall_ok:
        raise SystemExit(
            f"\nValidation pass-rate below threshold ({args.min_pass_rate*100:.2f}%). "
            "See data/quality_report.md for details."
        )

    print("\nAll good ✅")


if __name__ == "__main__":
    main()

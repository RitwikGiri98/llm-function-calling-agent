#!/usr/bin/env python3
"""
Create train/dev/test splits from processed/all_unified.jsonl.

Features:
- Family-aware stats (family = prefix before first '.' in tool name).
- Reserved tools -> TEST ONLY (cross-tool generalization).
- Stable, reproducible assignment via blake2b hash (seeded).
- Integrity checks (no overlaps; no reserved tools in train/dev).
- Writes: train.jsonl, dev.jsonl, test.jsonl, split_manifest.json.

Usage (defaults OK):
  python3 scripts/make_splits.py
  python3 scripts/make_splits.py --config configs/data_prep.yaml
"""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple, Set
import orjson

# Optional YAML config support (recommended).
try:
    import yaml  # pip install pyyaml
except Exception:
    yaml = None


# -------------------------
# IO helpers
# -------------------------

def read_jsonl(path: Path):
    with path.open("rb") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield orjson.loads(line)

def write_jsonl(path: Path, rows: List[Dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for r in rows:
            f.write(orjson.dumps(r))
            f.write(b"\n")

def load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    if yaml is None and path.suffix.lower() in {".yml", ".yaml"}:
        raise RuntimeError(
            f"YAML config provided ({path}) but PyYAML is not installed. "
            "Install with: python3 -m pip install pyyaml"
        )
    with path.open("r", encoding="utf-8") as f:
        if path.suffix.lower() in {".yml", ".yaml"}:
            return yaml.safe_load(f)
        return json.load(f)  # allow JSON config too


# -------------------------
# Split logic helpers
# -------------------------

def stable_hash(s: str, seed: int) -> int:
    """Stable int hash in [0, 1e9)."""
    h = hashlib.blake2b(digest_size=8, person=str(seed).encode("utf-8"))
    h.update(s.encode("utf-8", errors="ignore"))
    return int.from_bytes(h.digest(), "big")

def tool_family(tool_name: str) -> str:
    if not isinstance(tool_name, str) or not tool_name:
        return "none"
    return tool_name.split(".", 1)[0].lower() if "." in tool_name else tool_name.lower()

def collect_families_from_calls(example: Dict[str, Any]) -> Set[str]:
    calls = example.get("assistant", {}).get("tool_calls", []) or []
    fams: Set[str] = set()
    for c in calls:
        name = (c or {}).get("name")
        fams.add(tool_family(name))
    return fams or {"none"}

def collect_tools_from_calls(example: Dict[str, Any]) -> Set[str]:
    calls = example.get("assistant", {}).get("tool_calls", []) or []
    names: Set[str] = set()
    for c in calls:
        n = (c or {}).get("name")
        if n:
            names.add(n)
    return names

def example_key_for_hash(ex: Dict[str, Any]) -> str:
    user = ex.get("user") or ""
    tool_names = sorted(list(collect_tools_from_calls(ex)))
    meta_id = (ex.get("meta") or {}).get("id") or ""
    base = f"{user}||{'|'.join(tool_names)}||{meta_id}"
    if base.strip():
        return base
    # Controlled fallback (only fields that affect split semantics)
    return orjson.dumps({"user": ex.get("user"), "assistant": ex.get("assistant")}).decode("utf-8", "ignore")


# -------------------------
# Core split function
# -------------------------

def make_splits(
    inp: Path,
    outdir: Path,
    ratios: Tuple[float, float, float],
    seed: int,
    reserved_tools: Set[str],
) -> Dict[str, Any]:

    train_ratio, dev_ratio, test_ratio = ratios
    if abs((train_ratio + dev_ratio + test_ratio) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0")

    # Buckets and stats
    train: List[Dict[str, Any]] = []
    dev:   List[Dict[str, Any]] = []
    test:  List[Dict[str, Any]] = []

    total = 0
    forced_test = 0
    fam_dist = {"all": {}, "train": {}, "dev": {}, "test": {}}

    def inc(d: Dict[str, int], key: str, n: int = 1):
        d[key] = d.get(key, 0) + n

    for ex in read_jsonl(inp):
        total += 1
        fams = collect_families_from_calls(ex)
        names = collect_tools_from_calls(ex)
        for fam in fams:
            inc(fam_dist["all"], fam)

        # Force reserved tools to TEST
        if names & reserved_tools:
            test.append(ex)
            for fam in fams: inc(fam_dist["test"], fam)
            forced_test += 1
            continue

        # Stable hash assignment for the rest
        key = example_key_for_hash(ex)
        h = stable_hash(key, seed) % 10_000
        cutoff_train = int(train_ratio * 10_000)
        cutoff_dev   = int((train_ratio + dev_ratio) * 10_000)

        if h < cutoff_train:
            train.append(ex)
            for fam in fams: inc(fam_dist["train"], fam)
        elif h < cutoff_dev:
            dev.append(ex)
            for fam in fams: inc(fam_dist["dev"], fam)
        else:
            test.append(ex)
            for fam in fams: inc(fam_dist["test"], fam)

    # Integrity checks
    def id_set(rows: List[Dict[str, Any]]) -> Set[str]:
        out = set()
        for ex in rows:
            mid = (ex.get("meta") or {}).get("id")
            if mid:
                out.add(f"id::{mid}")
            else:
                out.add("h::" + str(stable_hash(example_key_for_hash(ex), seed)))
        return out

    ids_train = id_set(train)
    ids_dev   = id_set(dev)
    ids_test  = id_set(test)

    if ids_train & ids_dev or ids_train & ids_test or ids_dev & ids_test:
        raise RuntimeError("Overlap detected between splits (train/dev/test). Check input uniqueness.")

    # No reserved tools in train/dev
    def count_reserved(rows: List[Dict[str, Any]]) -> int:
        c = 0
        for ex in rows:
            if collect_tools_from_calls(ex) & reserved_tools:
                c += 1
        return c

    if count_reserved(train) or count_reserved(dev):
        raise RuntimeError("Reserved tools leaked into train/dev—this should never happen.")

    # Write outputs
    out_train = outdir / "train.jsonl"
    out_dev   = outdir / "dev.jsonl"
    out_test  = outdir / "test.jsonl"
    write_jsonl(out_train, train)
    write_jsonl(out_dev, dev)
    write_jsonl(out_test, test)

    manifest = {
        "input": str(inp),
        "seed": seed,
        "ratios": {"train": train_ratio, "dev": dev_ratio, "test": test_ratio},
        "counts": {"total": total, "train": len(train), "dev": len(dev), "test": len(test)},
        "forced_test_reserved_tools": sorted(list(reserved_tools)),
        "forced_test_examples": forced_test,
        "family_distribution": fam_dist,
        "notes": [
            "Family = prefix of tool name before first '.' (e.g., calendar.*, tickets.*).",
            "Reserved tools are forced to TEST to measure cross-tool generalization.",
            "Assignment uses a seeded blake2b hash over (user + tool names + meta.id).",
            "No overlaps across splits; script raises if integrity checks fail.",
        ],
    }
    (outdir / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


# -------------------------
# CLI
# -------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=str, default="data/processed/all_unified.jsonl")
    p.add_argument("--outdir", type=str, default="data/processed")
    p.add_argument("--train", type=float, default=0.80)
    p.add_argument("--dev", type=float, default=0.10)
    p.add_argument("--test", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reserved", type=str, nargs="*", default=[
        "calendar.cancel_event",
        "tickets.comment",
        "crm.search_contact",
        "weather.get_forecast",
    ])
    p.add_argument("--config", type=str, default="", help="YAML/JSON config with the same fields.")
    return p.parse_args()

def main():
    args = parse_args()

    # Merge config (optional)
    if args.config:
        cfg = load_config(Path(args.config))
        # paths
        processed_dir = cfg.get("paths", {}).get("processed_dir")
        if processed_dir:
            args.input = str(Path(processed_dir) / "all_unified.jsonl")
            args.outdir = processed_dir
        # splits
        if "splits" in cfg:
            args.train = float(cfg["splits"].get("train_ratio", args.train))
            args.dev   = float(cfg["splits"].get("dev_ratio", args.dev))
            args.test  = float(cfg["splits"].get("test_ratio", args.test))
            args.seed  = int(cfg["splits"].get("seed", args.seed))
        # reserved tools
        cvt = cfg.get("cross_vendor_test", {})
        if isinstance(cvt, dict) and cvt:
            r = []
            for _, tools in cvt.items():
                if tools:
                    r.extend(list(tools))
            if r:
                args.reserved = r

    inp = Path(args.input)
    outdir = Path(args.outdir)
    ratios = (args.train, args.dev, args.test)
    reserved_tools = set(args.reserved)

    print(f"Input:  {inp}")
    print(f"Outdir: {outdir}")
    print(f"Ratios: train={ratios[0]:.2f}, dev={ratios[1]:.2f}, test={ratios[2]:.2f}")
    print(f"Seed:   {args.seed}")
    print(f"Reserved tools (TEST-only): {sorted(list(reserved_tools))}")

    manifest = make_splits(inp, outdir, ratios, args.seed, reserved_tools)

    print("\n=== Split summary ===")
    print(json.dumps(manifest["counts"], indent=2))
    print("\nFamily distribution:")
    print(json.dumps(manifest["family_distribution"], indent=2))
    print("\nWrote:")
    print(outdir / "train.jsonl")
    print(outdir / "dev.jsonl")
    print(outdir / "test.jsonl")
    print(outdir / "split_manifest.json")


if __name__ == "__main__":
    main()

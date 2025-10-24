#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_splits.py
Deterministic, family-aware split for unified JSONL:
{
  "system": "...",
  "user": "...",
  "tools": [{"name":"...", "parameters":{"properties":{...}}}, ...],
  "assistant": {"tool_calls":[{"name":"...","arguments":{...}}]},
  "meta": {"source": "...", "id": 123}
}

Families are inferred as prefix before first dot (e.g., "calendar.create_event" -> "calendar").
You can reserve specific tools to TEST to probe cross-tool generalization.

Usage:
  python3 -m scripts.make_splits --input data/processed/all_unified.jsonl \
      --outdir data/processed --seed 42 \
      --train 0.8 --dev 0.1 --test 0.1 \
      --reserve calendar.cancel_event weather.get_forecast crm.search_contact
"""
import argparse, json, os, random, sys, hashlib
from pathlib import Path
from collections import defaultdict

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            yield json.loads(line)

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def tool_families(row):
    fams=set()
    tcalls = ((row.get("assistant") or {}).get("tool_calls")) or []
    if isinstance(tcalls, dict): tcalls=[tcalls]
    for c in tcalls:
        n = (c or {}).get("name","")
        fam = n.split(".",1)[0] if "." in n else n
        if fam: fams.add(fam)
    return fams

def row_hash(row, seed=42):
    h = hashlib.blake2b(digest_size=8, person=str(seed).encode("utf-8"))
    # hash user + tool names + meta.id for stable assignment
    user = (row.get("user") or "")
    h.update(user.encode("utf-8", errors="ignore"))
    tcalls = ((row.get("assistant") or {}).get("tool_calls")) or []
    if isinstance(tcalls, dict): tcalls=[tcalls]
    for c in tcalls:
        n=(c or {}).get("name","")
        h.update(n.encode("utf-8"))
    mid = str(((row.get("meta") or {}).get("id")))
    h.update(mid.encode("utf-8"))
    return int.from_bytes(h.digest(), byteorder="big")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="all_unified.jsonl")
    ap.add_argument("--outdir", required=True, help="output dir (writes train/dev/test.jsonl)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=float, default=0.8)
    ap.add_argument("--dev", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--reserve", nargs="*", default=[], help="tool names to force into TEST")
    args = ap.parse_args()

    assert abs(args.train + args.dev + args.test - 1.0) < 1e-6, "splits must sum to 1.0"

    rows = list(read_jsonl(args.input))
    n = len(rows)
    if n == 0:
        print("No rows found in input.", file=sys.stderr)
        sys.exit(1)

    # First pass: mark rows containing any reserved tool -> TEST
    reserved = set(args.reserve or [])
    test_rows, pool = [], []
    for r in rows:
        tcalls = ((r.get("assistant") or {}).get("tool_calls")) or []
        if isinstance(tcalls, dict): tcalls=[tcalls]
        has_reserved = any(((c or {}).get("name") in reserved) for c in tcalls)
        if has_reserved:
            test_rows.append(r)
        else:
            pool.append(r)

    # Assign remaining by seeded hash → buckets
    train_rows, dev_rows = [], []
    # Compute targets based on remaining pool
    rem = len(pool)
    target_train = int(round(rem * args.train))
    target_dev   = int(round(rem * args.dev))
    # remainder to test
    target_test_extra = rem - target_train - target_dev

    random.seed(args.seed)
    # Sorting by hash keeps determinism stable across runs
    pool_sorted = sorted(pool, key=lambda r: row_hash(r, args.seed))
    for i, r in enumerate(pool_sorted):
        if len(train_rows) < target_train:
            train_rows.append(r)
        elif len(dev_rows) < target_dev:
            dev_rows.append(r)
        else:
            test_rows.append(r)

    # Family diagnostics
    def fam_count(rows):
        dd=defaultdict(int)
        for r in rows:
            for f in tool_families(r): dd[f]+=1
        return dict(sorted(dd.items(), key=lambda kv: (-kv[1], kv[0])))

    outdir = Path(args.outdir)
    write_jsonl(outdir / "train.jsonl", train_rows)
    write_jsonl(outdir / "dev.jsonl",   dev_rows)
    write_jsonl(outdir / "test.jsonl",  test_rows)

    stats = {
        "input": args.input,
        "seed": args.seed,
        "ratios": {"train": args.train, "dev": args.dev, "test": args.test},
        "counts": {"total": n, "train": len(train_rows), "dev": len(dev_rows), "test": len(test_rows)},
        "forced_test_reserved_tools": sorted(reserved),
        "family_distribution": {
            "train": fam_count(train_rows),
            "dev":   fam_count(dev_rows),
            "test":  fam_count(test_rows),
        },
    }
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()

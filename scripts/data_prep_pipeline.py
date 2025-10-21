#!/usr/bin/env python3
"""
One-command data prep pipeline that calls the dataprep scripts in order.

Usage:
  python3 scripts/data_prep_pipeline.py --config configs/data_prep.yaml

You can skip steps:
  --skip-prepare --skip-repair --skip-align --skip-loosen --skip-split --skip-validate
"""

from __future__ import annotations
import argparse, subprocess, sys, shlex
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

def run(cmd: str):
    print(f"\n$ {cmd}")
    proc = subprocess.run(shlex.split(cmd), cwd=REPO_ROOT)
    if proc.returncode != 0:
        sys.exit(proc.returncode)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_prep.yaml")
    ap.add_argument("--skip-prepare", action="store_true")
    ap.add_argument("--skip-repair", action="store_true")
    ap.add_argument("--skip-align", action="store_true")
    ap.add_argument("--skip-loosen", action="store_true")
    ap.add_argument("--skip-split", action="store_true")
    ap.add_argument("--skip-validate", action="store_true")
    args = ap.parse_args()

    steps = []
    dp = "scripts/dataprep"  # new folder

    if not args.skip_prepare:
        steps.append(f"python3 {dp}/prepare_xlam_to_unified.py")
    if not args.skip_repair:
        steps.append(f"python3 {dp}/repair_tool_schemas.py")
    if not args.skip_align:
        steps.append(f"python3 {dp}/auto_align_schema_to_args.py")
    if not args.skip_loosen:
        steps.append(f"python3 {dp}/loosen_schemas.py")
    if not args.skip_split:
        steps.append(f"python3 {dp}/make_splits.py --config {args.config}")
    if not args.skip_validate:
        steps.append(f"python3 {dp}/validate_jsonl.py --strict-formats")

    for cmd in steps:
        run(cmd)

    print("\n✅ Data prep pipeline completed.")

if __name__ == "__main__":
    main()

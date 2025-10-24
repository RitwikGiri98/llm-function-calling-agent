#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_batched.py
Batched, left-padded evaluation for DEV/TEST on unified JSONL.
Metrics:
  - Tool Accuracy
  - Argument micro-F1
  - Exact JSON Structure (normalized)

Usage:
  python3 -m src.eval_batched --split dev \
      --data_dir data/processed \
      --adapter outputs/final_lr2e-4_s400/lora_adapter \
      --base HuggingFaceTB/SmolLM-135M-Instruct \
      --limit 300 --batch 16 --max_new 128 \
      --out_dir outputs/final_lr2e-4_s400
"""
import argparse, json, os, re, csv
from pathlib import Path
from typing import List, Dict, Any, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import PeftModel

# ---------- IO ----------
def read_jsonl(path, limit=None):
    rows=[]
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            rows.append(json.loads(line))
            if limit and len(rows)>=limit:
                break
    return rows

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

# ---------- Prompt rendering ----------
def render_tools_block(tools: List[Dict[str,Any]]) -> str:
    lines=[]
    for t in tools or []:
        name = t.get("name","")
        props = ((t.get("parameters") or {}).get("properties")) or {}
        arg_keys = ", ".join(sorted(list(props.keys())))
        lines.append(f"- {name}({arg_keys})")
    return "\n".join(lines) if lines else "(none)"

SYSTEM_BASE = (
    "You are a function-calling assistant. Return ONLY JSON of the form "
    "{\"tool_calls\":[{\"name\":..., \"arguments\":{...}}]}."
)

def build_prompt(row: Dict[str,Any]) -> str:
    tools = row.get("tools") or []
    tools_block = render_tools_block(tools)
    sys_msg = row.get("system") or SYSTEM_BASE
    user = row.get("user") or ""
    return f"<|system|>\n{sys_msg}\n<|tools|>\n{tools_block}\n<|user|>\n{user}\n<|assistant|>\n"

# ---------- JSON extraction & normalization ----------
def extract_balanced_tool_json(text: str):
    start = text.find('{"tool_calls"')
    if start == -1:
        return None
    s = text[start:]
    # balanced braces
    depth = 0
    end = None
    for i,ch in enumerate(s):
        if ch=="{": depth+=1
        elif ch=="}":
            depth-=1
            if depth==0:
                end=i+1
                break
    cand = s[:end] if end else s
    cand = re.sub(r",\s*([}\]])", r"\1", cand)
    try:
        return json.loads(cand)
    except Exception:
        # final repair: add missing closers
        repaired, stack=[], []
        for ch in s:
            repaired.append(ch)
            if ch=="{": stack.append("}")
            elif ch=="[": stack.append("]")
            elif ch in ("]","}"):
                if stack and ch==stack[-1]: stack.pop()
                else: break
            if not stack and "}" in repaired: break
        while stack: repaired.append(stack.pop())
        cand2="".join(repaired)
        cand2=re.sub(r",\s*([}\]])", r"\1", cand2)
        try:
            return json.loads(cand2)
        except Exception:
            return None

def normalize_calls(js):
    """Return list of {name, arguments(dict)}; sort by name for stable comparisons."""
    if not isinstance(js, dict): return []
    tc = js.get("tool_calls")
    if isinstance(tc, dict): tc=[tc]
    out=[]
    for c in tc or []:
        if not isinstance(c, dict): continue
        name=c.get("name","")
        args=c.get("arguments") or {}
        if not isinstance(args, dict): args={}
        out.append({"name":name, "arguments":args})
    # Sort by name for structure comparison (ties keep order)
    return sorted(out, key=lambda x: x.get("name",""))

# ---------- Metrics ----------
def tool_acc(pred_calls, gold_calls) -> float:
    pset = {c["name"] for c in pred_calls}
    gset = {c["name"] for c in gold_calls}
    return 1.0 if pset==gset else 0.0

def arg_micro_f1(pred_calls, gold_calls) -> float:
    # flatten to (name,key,value) triples (strings for robust compare)
    def triples(calls):
        out=[]
        for c in calls:
            n=c.get("name","")
            for k,v in (c.get("arguments") or {}).items():
                out.append((n, str(k), json.dumps(v, ensure_ascii=False)))
        return out
    p=triples(pred_calls); g=triples(gold_calls)
    pset=set(p); gset=set(g)
    tp=len(pset & gset); fp=len(pset - gset); fn=len(gset - pset)
    prec = tp/(tp+fp) if (tp+fp)>0 else 0.0
    rec  = tp/(tp+fn) if (tp+fn)>0 else 0.0
    f1 = (2*prec*rec/(prec+rec)) if (prec+rec)>0 else 0.0
    return f1

def exact_struct(pred_calls, gold_calls) -> float:
    # normalize argument key order for deterministic comparison
    def norm(calls):
        out=[]
        for c in calls:
            args=c.get("arguments") or {}
            args_norm={k:args[k] for k in sorted(args.keys())}
            out.append({"name":c.get("name",""), "arguments":args_norm})
        return out
    return 1.0 if norm(pred_calls)==norm(gold_calls) else 0.0

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev","test"])
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--base", default="HuggingFaceTB/SmolLM-135M-Instruct")
    ap.add_argument("--adapter", default=None, help="PEFT adapter path")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--out_dir", default="outputs/eval")
    args = ap.parse_args()

    split_path = Path(args.data_dir) / f"{args.split}.jsonl"
    rows = read_jsonl(split_path, limit=args.limit)

    # model/tokenizer
    tok = AutoTokenizer.from_pretrained(args.base, use_fast=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=dtype,
        device_map="auto" if device=="cuda" else None
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    # batched loop
    all_records = []
    for i in range(0, len(rows), args.batch):
        batch = rows[i:i+args.batch]
        prompts = [build_prompt(r) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        enc = {k: v.to(model.device) for k,v in enc.items()}

        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=args.max_new, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id
            )
        dec = tok.batch_decode(out, skip_special_tokens=True)

        for r, text in zip(batch, dec):
            pred_js = extract_balanced_tool_json(text) or {}
            pred_calls = normalize_calls(pred_js)
            gold_calls = normalize_calls((r.get("assistant") or {}))

            rec = {
                "id": (r.get("meta") or {}).get("id"),
                "tool_acc": tool_acc(pred_calls, gold_calls),
                "arg_f1": arg_micro_f1(pred_calls, gold_calls),
                "exact_struct": exact_struct(pred_calls, gold_calls),
            }
            all_records.append(rec)

    # save records + metrics
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / f"final_{args.split}_records.csv"
    with open(rec_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id","tool_acc","arg_f1","exact_struct"])
        w.writeheader()
        w.writerows(all_records)

    # means
    def mean(col): 
        vals=[float(r[col]) for r in all_records if r[col] is not None]
        return sum(vals)/len(vals) if vals else 0.0

    metrics = {
        "tool_acc": mean("tool_acc"),
        "arg_f1": mean("arg_f1"),
        "exact_struct": mean("exact_struct")
    }
    write_json(out_dir / f"final_{args.split}_metrics.json", metrics)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()

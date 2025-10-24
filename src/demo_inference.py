#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
demo_inference.py
Interactive inference demo:
- Few-shot examples (weather + calendar)
- Decision rubric in system
- Robust JSON extraction + repair
- Post-gen validator to nudge tool and fill obvious args

Usage:
  python3 -m src.demo_inference \
      --base HuggingFaceTB/SmolLM-135M-Instruct \
      --adapter outputs/final_lr2e-4_s400/lora_adapter \
      --max_new 256
"""
import argparse, json, re, sys
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

TOOLS = [
    {"name":"calendar.create_event","parameters":{"properties":{
        "title":{}, "date":{}, "time":{}, "duration_min":{}
    }}},
    {"name":"weather.get_forecast","parameters":{"properties":{
        "city":{}, "day":{}
    }}},
    {"name":"crm.search_contact","parameters":{"properties":{
        "name":{}, "email":{}
    }}},
]

SYSTEM = (
    "You are a function-calling assistant. Return ONLY JSON of the form "
    "{\"tool_calls\":[{\"name\":..., \"arguments\":{...}}]}.\n\n"
    "Decision rubric:\n"
    "- If the user asks to schedule/create/arrange a meeting/event → use calendar.create_event.\n"
    "- If the user asks about weather/forecast/temperature → use weather.get_forecast.\n"
    "- If the user asks to find a person by name/email → use crm.search_contact.\n"
    "Always copy argument names exactly as shown in the tool signatures."
)

FS1_USER  = "what's the forecast for Paris tomorrow?"
FS1_ANS   = {"tool_calls":[{"name":"weather.get_forecast",
                            "arguments":{"city":"Paris","day":"tomorrow"}}]}

FS2_USER  = "schedule a 45 minute meeting at 10am tomorrow titled 'Design review'"
FS2_ANS   = {"tool_calls":[{"name":"calendar.create_event",
                            "arguments":{"title":"Design review","date":"tomorrow","time":"10am","duration_min":"45"}}]}

def render_tools_block(tools):
    lines=[]
    for t in tools:
        name=t.get("name","")
        props=((t.get("parameters") or {}).get("properties")) or {}
        arg_keys=", ".join(sorted(props.keys()))
        lines.append(f"- {name}({arg_keys})")
    return "\n".join(lines)

def build_prompt(user_text, tools):
    tools_block = render_tools_block(tools)
    fs1 = json.dumps(FS1_ANS, ensure_ascii=False)
    fs2 = json.dumps(FS2_ANS, ensure_ascii=False)
    return (
        f"<|system|>\n{SYSTEM}\n"
        f"<|tools|>\n{tools_block}\n"
        f"<|user|>\n{FS1_USER}\n<|assistant|>\n{fs1}\n"
        f"<|user|>\n{FS2_USER}\n<|assistant|>\n{fs2}\n"
        f"<|user|>\n{user_text}\n<|assistant|>\n"
    )

def extract_balanced_tool_json(text: str):
    start = text.find('{"tool_calls"')
    if start == -1:
        return None
    s = text[start:]
    depth=0; end=None
    for i,ch in enumerate(s):
        if ch=="{": depth+=1
        elif ch=="}":
            depth-=1
            if depth==0:
                end=i+1; break
    if end:
        try: return json.loads(s[:end])
        except Exception: pass
    # Repair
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
    cand="".join(repaired)
    cand=re.sub(r",\s*([}\]])", r"\1", cand)
    try: return json.loads(cand)
    except Exception: return None

DATE_PATTERNS = r"(tomorrow|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
TIME_PATTERNS = r"(\d{1,2}(:\d{2})?\s?(am|pm))"
DUR_PATTERNS  = r"(\d{1,3})\s*(minutes|min|minute)"

def guess_calendar_args(user: str):
    args={}
    m = re.search(r"'([^']+)'|\"([^\"]+)\"", user)
    if m: args["title"] = m.group(1) or m.group(2)
    m = re.search(DATE_PATTERNS, user, flags=re.I)
    if m: args["date"] = m.group(1).lower()
    m = re.search(TIME_PATTERNS, user, flags=re.I)
    if m: args["time"] = m.group(1).lower()
    m = re.search(DUR_PATTERNS, user, flags=re.I)
    if m: args["duration_min"] = m.group(1)
    return args

def guess_weather_args(user: str):
    args={}
    m = re.search(r"for\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)", user)
    if m: args["city"] = m.group(1)
    m = re.search(DATE_PATTERNS, user, flags=re.I)
    if m: args["day"] = m.group(1).lower()
    return args

def validate_and_nudge(user, js):
    tcalls = js.get("tool_calls") if isinstance(js, dict) else None
    if isinstance(tcalls, dict): tcalls=[tcalls]
    if not isinstance(tcalls, list) or not tcalls:
        tcalls=[{"name":"", "arguments":{}}]

    u = user.lower()
    want=None
    if any(k in u for k in ["schedule","meeting","calendar","create event","arrange"]):
        want="calendar.create_event"
    elif any(k in u for k in ["weather","forecast","temperature"]):
        want="weather.get_forecast"

    if want: tcalls[0]["name"]=want
    args = tcalls[0].get("arguments") or {}
    if not isinstance(args, dict): args={}

    if tcalls[0]["name"]=="calendar.create_event":
        guess=guess_calendar_args(user)
        for k in ["title","date","time","duration_min"]:
            if k not in args and k in guess: args[k]=guess[k]

    if tcalls[0]["name"]=="weather.get_forecast":
        guess=guess_weather_args(user)
        for k in ["city","day"]:
            if k not in args and k in guess: args[k]=guess[k]

    tcalls[0]["arguments"]=args
    return {"tool_calls": tcalls}

def run_once(user, model, tok, max_new=256):
    prompt = build_prompt(user, TOOLS)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **enc, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id
        )
    text = tok.decode(out[0], skip_special_tokens=True)
    js = extract_balanced_tool_json(text) or {"tool_calls":[{"name":"", "arguments":{}}]}
    js = validate_and_nudge(user, js)
    return js, text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="HuggingFaceTB/SmolLM-135M-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max_new", type=int, default=256)
    args = ap.parse_args()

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

    samples = [
        "schedule a 30 minute meeting tomorrow at 3pm titled 'Sprint sync'",
        "what's the forecast for Bangalore on Friday?"
    ]
    print("### Demo (press Ctrl+C to exit) ###\n")
    for q in samples:
        js, preview = run_once(q, model, tok, max_new=args.max_new)
        print("USER:", q)
        print("JSON:", json.dumps(js, indent=2, ensure_ascii=False))
        print("-"*60)

    # Interactive loop
    try:
        while True:
            q = input("You> ").strip()
            if not q: continue
            js, _ = run_once(q, model, tok, max_new=args.max_new)
            print(json.dumps(js, indent=2, ensure_ascii=False))
    except (EOFError, KeyboardInterrupt):
        pass

if __name__ == "__main__":
    main()

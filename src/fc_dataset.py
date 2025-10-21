# src/fc_dataset.py
from __future__ import annotations
from typing import Dict, Any, List, Tuple
from pathlib import Path
import json

from datasets import Dataset
from transformers import PreTrainedTokenizerBase

SYSTEM_FALLBACK = (
    'You are a function-calling assistant. '
    'When a tool is appropriate, return ONLY JSON: {"tool_calls":[{"name":..., "arguments":{...}}]}.'
)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def render_example(ex: Dict[str, Any]) -> Tuple[str, str]:
    """
    Render a single-turn prompt with an explicit tool inventory,
    and return (prompt_text, target_json_string).
    """
    sys = ex.get("system") or SYSTEM_FALLBACK
    user = ex.get("user") or ""
    tools = ex.get("tools") or []

    # Compact tool inventory: name + parameter keys
    tool_lines = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        name = t.get("name")
        params = (t.get("parameters") or {})
        props = (params.get("properties") or {})
        keys = ", ".join(sorted(props.keys()))
        if name:
            tool_lines.append(f"- {name}({keys})")
    tool_block = "\n".join(tool_lines) if tool_lines else "(none)"

    # Target JSON from assistant.tool_calls
    calls = ((ex.get("assistant") or {}).get("tool_calls")) or []
    target = {"tool_calls": []}
    for c in calls:
        if isinstance(c, dict) and c.get("name") and isinstance(c.get("arguments"), dict):
            target["tool_calls"].append({"name": c["name"], "arguments": c["arguments"]})

    prompt = (
        f"<|system|>\n{sys}\n"
        f"<|tools|>\nAvailable tools:\n{tool_block}\n"
        f"<|user|>\n{user}\n"
        f"<|assistant|>\n"
    )
    return prompt, json.dumps(target, ensure_ascii=False)

def make_sft_dataset(
    tokenizer: PreTrainedTokenizerBase,
    path: str,
    max_seq_len: int,
    pack_to_max_len: bool = False,
) -> Dataset:
    """
    Build a supervised fine-tuning dataset where loss is applied only on the target JSON.
    """
    rows = load_jsonl(path)

    prompts, targets = [], []
    for ex in rows:
        p, t = render_example(ex)
        prompts.append(p)
        targets.append(t)

    # Concatenate prompt + target; later we mask the prompt in labels.
    texts = [p + t for p, t in zip(prompts, targets)]

    # Tokenize full texts once
    enc = tokenizer(
        texts,
        max_length=max_seq_len,
        truncation=True,
        padding=False,
        return_offsets_mapping=False,
        add_special_tokens=False,
    )

    # Compute prompt lengths to mask labels
    prompt_lens = []
    for p in prompts:
        prompt_ids = tokenizer(
            p,
            max_length=max_seq_len,
            truncation=True,
            padding=False,
            add_special_tokens=False,
        )["input_ids"]
        prompt_lens.append(len(prompt_ids))

    # Build labels: -100 for prompt tokens, token id for target tokens
    labels = []
    for i, input_ids in enumerate(enc["input_ids"]):
        pl = prompt_lens[i]
        lab = [-100] * len(input_ids)
        for j in range(pl, len(input_ids)):
            lab[j] = input_ids[j]
        labels.append(lab)

    ds = Dataset.from_dict({
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
    })
    return ds

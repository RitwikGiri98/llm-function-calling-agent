# src/fc_dataset_streaming.py
from __future__ import annotations
from typing import Dict, Any, Iterator, Tuple, List
from pathlib import Path
import json
import torch
from torch.utils.data import IterableDataset
from transformers import PreTrainedTokenizerBase

SYSTEM_FALLBACK = (
    'You are a function-calling assistant. '
    'When a tool is appropriate, return ONLY JSON: {"tool_calls":[{"name":..., "arguments":{...}}]}.'
)

def _render_example(ex: Dict[str, Any]) -> Tuple[str, str]:
    sys = ex.get("system") or SYSTEM_FALLBACK
    user = ex.get("user") or ""
    tools = ex.get("tools") or []
    # compact tool inventory
    lines = []
    for t in tools:
        if isinstance(t, dict):
            name = t.get("name")
            props = ((t.get("parameters") or {}).get("properties") or {})
            keys = ", ".join(sorted(props.keys()))
            if name:
                lines.append(f"- {name}({keys})")
    tool_block = "\n".join(lines) if lines else "(none)"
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

class FCJsonlStream(IterableDataset):
    def __init__(self, tokenizer: PreTrainedTokenizerBase, path: str, max_seq_len: int):
        self.tokenizer = tokenizer
        self.path = path
        self.max_seq_len = max_seq_len

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        tk = self.tokenizer
        with Path(self.path).open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ex = json.loads(line)
                prompt, target = _render_example(ex)
                text = prompt + target

                ids_full = tk(
                    text,
                    max_length=self.max_seq_len,
                    truncation=True,
                    padding=False,
                    add_special_tokens=False,
                )["input_ids"]

                prompt_len = len(
                    tk(prompt, max_length=self.max_seq_len, truncation=True, padding=False, add_special_tokens=False)["input_ids"]
                )

                labels = [-100] * len(ids_full)
                for j in range(prompt_len, len(ids_full)):
                    labels[j] = ids_full[j]

                yield {
                    "input_ids": torch.tensor(ids_full, dtype=torch.long),
                    "attention_mask": torch.ones(len(ids_full), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }

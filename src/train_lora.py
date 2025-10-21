# src/train_lora.py
from __future__ import annotations
import argparse, os, inspect
import torch
import torch.nn as nn

def infer_lora_targets(model) -> list[str]:
    """
    Inspect module names to pick good LoRA injection points.
    Works across LLaMA/Qwen/GPT2-ish/SmolLM variants.
    """
    # candidate name substrings in priority order
    patterns = [
        "q_proj", "k_proj", "v_proj", "o_proj",       # LLaMA/Qwen style attn
        "gate_proj", "up_proj", "down_proj",          # LLaMA/Qwen MLP
        "c_attn", "c_proj",                           # GPT-2 style attn
        "fc_in", "fc_out", "mlp.fc1", "mlp.fc2"       # catch-alls
    ]
    found = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            for p in patterns:
                if p in name:
                    found.add(p)
    # map back to actual module names present in this model
    targets = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(p in name for p in found):
                # Use the leaf name (after last dot) so PEFT can match
                leaf = name.split(".")[-1]
                targets.append(leaf)
    # de-duplicate while keeping order
    seen = set()
    ordered = []
    for t in targets:
        if t not in seen:
            seen.add(t)
            ordered.append(t)
    # sensible fallback
    if not ordered:
        ordered = ["q_proj","k_proj","v_proj","o_proj"]
    return ordered

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_callback import EarlyStoppingCallback
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# streaming dataset (no big upfront tokenization)
from .fc_dataset_streaming import FCJsonlStream


# ------------------
# helpers
# ------------------
def load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f)

def pick_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)

class DataCollatorFC:
    """
    Pads variable-length tensors in a batch.
    - input_ids: pad with tokenizer.pad_token_id
    - attention_mask: pad with 0
    - labels: pad with -100
    """
    def __init__(self, pad_token_id: int, label_pad_id: int = -100):
        from torch.nn.utils.rnn import pad_sequence
        self.pad_sequence = pad_sequence
        self.pad_token_id = pad_token_id
        self.label_pad_id = label_pad_id

    def __call__(self, batch):
        input_ids = [ex["input_ids"] for ex in batch]
        attn      = [ex["attention_mask"] for ex in batch]
        labels    = [ex["labels"] for ex in batch]
        ids  = self.pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id)
        am   = self.pad_sequence(attn,      batch_first=True, padding_value=0)
        labs = self.pad_sequence(labels,    batch_first=True, padding_value=self.label_pad_id)
        return {"input_ids": ids, "attention_mask": am, "labels": labs}


# ------------------
# main
# ------------------
def main():
    # ---- Args & config ----
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/train_lora.yaml")
    args = ap.parse_args()
    cfg = load_yaml(args.config)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    peft_cfg  = cfg["peft"]
    train_cfg = cfg["train"]
    eval_cfg  = cfg["eval"]
    log_cfg   = cfg["logging"]
    hw_cfg    = cfg["hardware"]

    # ---- Device / precision ----
    device = pick_device(hw_cfg.get("device", "auto"))
    is_cuda = device.type == "cuda"
    is_mps  = device.type == "mps"

    # CUDA can use bf16 if available; MPS stays fp16
    use_bf16 = bool(hw_cfg.get("bf16", False)) and is_cuda and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float16

    # ---- Tokenizer ----
    model_name = model_cfg["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Model (MPS-safe load: no device_map="auto") ----
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        device_map=None,   # important: avoid meta/offload on Apple Silicon
    )
    model.to(device)

    # Gradient checkpointing: OFF on MPS to avoid autograd issues
    if model_cfg.get("use_gradient_checkpointing", False) and not is_mps:
        model.gradient_checkpointing_enable()
    else:
        model.gradient_checkpointing_disable()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    # ---- PEFT / LoRA ----
    if peft_cfg.get("enabled", True):
        # target modules
        tm = peft_cfg.get("target_modules", "auto")
        if tm == "auto" or (isinstance(tm, str) and tm.lower() == "auto"):
            target_modules = infer_lora_targets(model)
        elif isinstance(tm, list):
            target_modules = tm
        else:
            target_modules = ["q_proj","k_proj","v_proj","o_proj"]

        lcfg = LoraConfig(
            r=int(peft_cfg.get("r", 32)),
            lora_alpha=int(peft_cfg.get("alpha", 64)),
            lora_dropout=float(peft_cfg.get("dropout", 0.1)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        # Skip k-bit prep on MPS (CUDA-only)
        if is_cuda:
            try:
                model = prepare_model_for_kbit_training(model)
            except Exception:
                pass
        model = get_peft_model(model, lcfg)
        model.print_trainable_parameters()
        model.to(device)


    # ---- Datasets (streaming) ----
    max_len    = int(data_cfg.get("max_seq_len", 512))
    train_path = data_cfg["train_file"]
    eval_path  = data_cfg["eval_file"]

    train_ds = FCJsonlStream(tokenizer, train_path, max_len)
    eval_ds  = FCJsonlStream(tokenizer, eval_path,  max_len)

    collator = DataCollatorFC(pad_token_id=tokenizer.pad_token_id)

    # ---- TrainingArguments (version-safe kwargs) ----
    out_dir = log_cfg.get("output_dir", "outputs/run")
    os.makedirs(out_dir, exist_ok=True)

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    has_evaluation_strategy = "evaluation_strategy" in ta_params   # v4
    has_eval_strategy       = "eval_strategy" in ta_params         # v5+
    has_fp16_flag           = "fp16" in ta_params
    has_bf16_flag           = "bf16" in ta_params
    has_save_strategy       = "save_strategy" in ta_params
    has_max_steps           = "max_steps" in ta_params
    has_compile             = "torch_compile" in ta_params
    has_num_workers         = "dataloader_num_workers" in ta_params
    has_pin_memory          = "dataloader_pin_memory" in ta_params
    has_remove_unused       = "remove_unused_columns" in ta_params

    eval_kw = {}
    if has_evaluation_strategy:
        eval_kw["evaluation_strategy"] = eval_cfg.get("evaluation_strategy", "steps")
    elif has_eval_strategy:
        eval_kw["eval_strategy"] = eval_cfg.get("evaluation_strategy", "steps")

    save_kw = {}
    if has_save_strategy:
        save_kw["save_strategy"] = eval_cfg.get("save_strategy", "steps")

    precision_kw = {}
    if has_bf16_flag:
        precision_kw["bf16"] = use_bf16
    if has_fp16_flag:
        precision_kw["fp16"] = (not use_bf16)  # fp16 on MPS/CPU; CUDA uses bf16 if available

    misc_dl_kw = {}
    if has_num_workers:
        misc_dl_kw["dataloader_num_workers"] = 0     # macOS + tokenizers → safer
    if has_pin_memory:
        misc_dl_kw["dataloader_pin_memory"] = False  # better on MPS
    if has_compile:
        misc_dl_kw["torch_compile"] = False          # avoid compile on MPS

    # Important for IterableDataset: don't let Trainer prune features
    remove_unused_kw = {"remove_unused_columns": False} if has_remove_unused else {}

    max_steps_val = int(train_cfg.get("max_steps", -1))
    max_steps_kw = {"max_steps": max_steps_val} if (has_max_steps and max_steps_val > 0) else {}

    targs = TrainingArguments(
        output_dir=out_dir,
        learning_rate=float(train_cfg.get("learning_rate", 1e-5)),
        num_train_epochs=int(train_cfg.get("num_epochs", 1)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 32)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_steps=int(train_cfg.get("warmup_steps", 50)),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),

        logging_steps=int(log_cfg.get("logging_steps", 10)),
        logging_dir=os.path.join(out_dir, "logs"),
        report_to=list(log_cfg.get("report_to", ["tensorboard"])),

        eval_steps=int(eval_cfg.get("eval_steps", 50)),
        save_steps=int(eval_cfg.get("save_steps", 100)),
        save_total_limit=int(eval_cfg.get("save_total_limit", 2)),
        load_best_model_at_end=bool(eval_cfg.get("load_best_model_at_end", True)),
        metric_for_best_model=eval_cfg.get("metric_for_best_model", "eval_loss"),
        greater_is_better=bool(eval_cfg.get("greater_is_better", False)),

        **eval_kw,
        **save_kw,
        **precision_kw,
        **misc_dl_kw,
        **remove_unused_kw,
        **max_steps_kw,
    )

    # ---- Trainer ----
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,    # <- just pass it
        eval_dataset=eval_ds,
        data_collator=collator,
        tokenizer=tokenizer,       # v5 warns but OK
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # ---- Train ----
    trainer.train()
    trainer.save_model(out_dir)  # saves LoRA adapter when PEFT is active
    print(f"✅ Saved model artifacts to: {out_dir}")

if __name__ == "__main__":
    # macOS-friendly env defaults if user didn't set them
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    main()

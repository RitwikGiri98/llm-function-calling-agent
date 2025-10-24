# Function-Calling Agent for Real SaaS Workflows

Turn natural-language requests into structured JSON tool calls (calendar, weather, CRM).
Fine-tuned small LLM with LoRA/PEFT, reproducible data pipeline, batched evaluation, and a robust inference demo.

## ✨ Highlights

- **Task**: Choose the right tool and fill valid JSON arguments
- **Dataset**: Salesforce xLAM Function-Calling 60k (normalized + validated)
- **Model**: HuggingFaceTB/SmolLM-135M-Instruct + LoRA (r=16, α=32, dropout=0.05)
- **Metrics** (TEST, n=300): Tool-Acc 0.973 · Arg-F1 0.083 · Exact-Struct 0.037
- **Inference**: Few-shot prompts + decision rubric + JSON repair + light validator

## 📦 Repo Structure

```
llm-fc-agent/
├── configs/
│   ├── splits.yaml              # split ratios + reserved tools
│   └── train_lora.yaml          # model/LoRA/training args
├── data/
│   ├── raw/                     # downloaded sources (xLAM)
│   └── processed/               # all_unified.jsonl + train/dev/test.jsonl
├── outputs/
│   └── final_lr2e-4_s400/       # metrics, records, (adapter hosted externally)
├── notebooks/
│   └── LLM_FC_AGENT.ipynb       # end-to-end, graded submission
├── scripts/
│   ├── download_xlam.py         # pulls xLAM 60k
│   ├── prepare_xlam_to_unified.py# normalize -> unified schema
│   └── make_splits.py           # deterministic, family-aware splits
├── src/
│   ├── fc_dataset.py            # JsonlDataset + collator (left padding)
│   ├── train_lora.py            # LoRA/PEFT training
│   ├── eval_batched.py          # DEV/TEST eval (batched, left padded)
│   └── demo_inference.py        # few-shot + JSON repair + validator
├── requirements.txt
└── README.md
```

## 🚀 Quickstart

### Option A — Colab (recommended)

1. Open `notebooks/LLM_FC_AGENT.ipynb` in Colab
2. Runtime → T4 GPU
3. Run cells sequentially (data → train → eval → inference)

### Option B — Local (Python 3.10+)

```bash
# 0) Environment
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -U pip
pip install -r requirements.txt

# 1) Data: download + normalize + splits
python3 -m scripts.download_xlam
python3 -m scripts.prepare_xlam_to_unified
python3 -m scripts.make_splits --config configs/splits.yaml

# 2) Train LoRA (final config lives in configs/train_lora.yaml)
python3 -m src.train_lora --config configs.train_lora.yaml

# 3) Evaluate (DEV/TEST)
python3 -m src.eval_batched --split dev --adapter outputs/final_lr2e-4_s400/lora_adapter --limit 300 --batch 16
python3 -m src.eval_batched --split test --adapter outputs/final_lr2e-4_s400/lora_adapter --limit 300 --batch 16

# 4) Inference demo (JSON tool_calls)
python3 -m src.demo_inference --adapter outputs/final_lr2e-4_s400/lora_adapter
```

**Note**: Keep large files out of Git (use `.gitignore`, LFS, or push adapters to the Hugging Face Hub and link below).

## 🧪 Data Pipeline

- **Source**: Salesforce [xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) (accept HF terms)
- **Normalization**: Unified to:

```json
{
  "system": "...",
  "user": "...",
  "tools": [{"name":"...", "parameters":{"properties":{...}}}],
  "assistant": {"tool_calls":[{"name":"...","arguments":{...}}]},
  "meta": {"source":"xlam","id":123}
}
```

- **Validation/Repair**: schema checks, argument type coercion, JSON parsing repair
- **Splits**: deterministic (seed=42) with family-aware separation (e.g., `calendar.*` disjoint)

## 🧠 Model & Training

- **Base**: HuggingFaceTB/SmolLM-135M-Instruct (fits 125M–1.3B guidance)
- **PEFT/LoRA**: r=16, α=32, dropout=0.05; attention & MLP target modules
- **Tokenizer**: left padding for batched decoding (decoder-only)
- **Context**: 192 tokens (smoke/final runs)
- **HPO**: LR ∈ {5e-5, 1e-4, 2e-4}; pick by Arg-F1, then Exact-Struct, then Tool-Acc

**Train** (example):

```bash
python3 -m src.train_lora --config configs/train_lora.yaml
# adapter → outputs/final_lr2e-4_s400/lora_adapter/
```

## 📈 Evaluation

### Metrics

- **Tool Accuracy**: set equality of predicted vs. gold tool names
- **Argument micro-F1**: micro-F1 over (tool, key, value) triples
- **Exact Structure**: exact match of full `tool_calls` JSON

### Run (sampled DEV/TEST 300 rows):

```bash
python3 -m src.eval_batched --split dev  --adapter outputs/final_lr2e-4_s400/lora_adapter --limit 300 --batch 16 --max_new 128
python3 -m src.eval_batched --split test --adapter outputs/final_lr2e-4_s400/lora_adapter --limit 300 --batch 16 --max_new 128
```

### Artifacts

```
outputs/final_lr2e-4_s400/
  ├─ final_dev_metrics.json
  ├─ final_dev_records.csv
  ├─ final_test_metrics.json
  └─ final_test_records.csv
```

### Results (TEST, n=300)

| Tool-Acc ↑ | Arg-F1 ↑ | Exact-Struct ↑ |
|------------|----------|----------------|
| 0.973      | 0.083    | 0.037          |

## 🔧 Inference (Function-Calling)

- Few-shot prompts (weather + calendar)
- Decision rubric in system message
- JSON repair (balanced braces/brackets)
- Validator (nudges tool; fills obvious args from user text)

```bash
python3 -m src.demo_inference --adapter outputs/final_lr2e-4_s400/lora_adapter
# → {"tool_calls":[{"name":"calendar.create_event","arguments":{"title":"...","date":"...","time":"...","duration_min":"..."}}]}
```

## 📚 Reproducibility

- Deterministic splits (seed=42) + family-aware
- Config-first (`configs/*.yaml`)
- Versions pinned in `requirements.txt`
- Large artifacts excluded from Git; metrics/plots committed

### .gitignore (excerpt)

```
data/**
!data/.gitkeep
outputs/**/lora_adapter/**
outputs/**/checkpoints/**
**/__pycache__/
.cache/
```

## 🧭 Roadmap / Future Work

- [ ] Schema-aware decoding / constrained sampling
- [ ] Normalizers for dates/times/IDs
- [ ] Longer training / larger subset; consider teacher distillation
- [ ] Per-tool validators + confidence thresholds

## 📄 License & Data

- **Code**: MIT (or your chosen license)
- **Data**: Salesforce xLAM Function-Calling 60k — subject to its license/terms

## 🔗 Model / Weights (optional)

- **LoRA adapter on the Hugging Face Hub**: `<link if published>`
- **Or GitHub Release asset**: `<link>`

## 🙏 Acknowledgments

- Salesforce xLAM dataset
- Hugging Face transformers, datasets, accelerate, peft
- Community PEFT/LoRA best practices

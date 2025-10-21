Function-Calling Agent — Fine-Tuning Project

Fine-tune a pre-trained LLM to select tools and emit valid JSON arguments for real SaaS workflows (calendar, tickets, CRM, weather, etc.).

Status & Milestones

 Project scaffold and environment

 Dataset acquired (xLAM 60k)

 Data normalization & schema alignment (unified SFT)

 Train/dev/test splits with reserved test-only tools

 Validation (schema + arguments) — 100% pass (post-repair/align/loosen)

 Model selection & justification

 Fine-tuning loop (callbacks, logging, checkpoints)

 Hyperparameter search (≥3 configs) + comparison

 Evaluation vs. baseline (metrics + latency)

 Error analysis (failure buckets + exemplars)

 Inference pipeline (API/UI demo)

 Video walkthrough (5–10 min) & final docs

Repo Structure
llm-fc-agent/
├── configs/
│   └── data_prep.yaml
├── scripts/
│   ├── data_prep_pipeline.py
│   └── dataprep/
│       ├── prepare_xlam_to_unified.py
│       ├── repair_tool_schemas.py
│       ├── auto_align_schema_to_args.py
│       ├── loosen_schemas.py
│       ├── make_splits.py
│       └── validate_jsonl.py
├── data/
│   ├── raw/                # original datasets
│   └── processed/          # unified + splits + manifest
├── src/                    # training, eval, inference (TBD)
├── notebooks/              # EDA/results/presentation (TBD)
├── assets/                 # charts & figures
└── docs/                   # data card, hpo notes, eval details

Quickstart
Environment
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -U pip setuptools wheel
python3 -m pip install datasets fastjsonschema orjson pyyaml pandas "huggingface_hub[cli]"

One-command Data Prep
python3 scripts/data_prep_pipeline.py --config configs/data_prep.yaml


Outputs:

data/processed/all_unified.jsonl

data/processed/{train,dev,test}.jsonl

data/processed/split_manifest.json

data/quality_report.md

Re-run parts:

# up to schema fixes only
python3 scripts/data_prep_pipeline.py --skip-split --skip-validate
# just re-split with YAML
python3 scripts/data_prep_pipeline.py --skip-prepare --skip-repair --skip-align --skip-loosen --skip-validate --config configs/data_prep.yaml
# only validate
python3 scripts/data_prep_pipeline.py --skip-prepare --skip-repair --skip-align --skip-loosen --skip-split

Dataset Prep (Completed)

Source: Salesforce xLAM Function-Calling 60k (gated).
Processing steps:

Normalize raw → unified SFT (system, user, tools[], assistant.tool_calls[]).

Repair parameters to valid JSON Schema (string/int/number/boolean/array; enums; formats).

Auto-align schema types to observed arguments (widen types).

Loosen over-strict schemas (drop required, widen array items types).

Split into train/dev/test with test-only reserved tools (cross-tool generalization).

Validate arguments vs. schema (example-level & call-level).

Current counts:

Train: 48,077

Dev: 6,013

Test: 5,910

Total: 60,000

Validation: data/quality_report.md — current pass: 100% examples / 100% calls.

Config: configs/data_prep.yaml

paths:
  processed_dir: "data/processed"
splits:
  train_ratio: 0.80
  dev_ratio: 0.10
  test_ratio: 0.10
  seed: 42
cross_vendor_test:
  calendar: ["calendar.cancel_event"]
  tickets:  ["tickets.comment"]
  crm:      ["crm.search_contact"]
  weather:  ["weather.get_forecast"]

Model & Training (TBD)

Base model: (e.g., Mistral-7B-Instruct) — rationale, license, context length.

Method: PEFT/LoRA (target modules), precision, gradient checkpointing.

Trainer: early stopping, best-checkpoint, periodic eval, logging (W&B/MLflow).

Repro: requirements.txt / environment.yml + fixed seed.

To include later:

Hardware & tokens/sec

Training command(s)

Links to experiment runs

Hyperparameter Optimization (TBD)

Objective: dev argument-F1 (tie-breaker: tool-selection accuracy).

Space: LR; LoRA r/α/dropout; batch/accum; epochs; warmup.

Trials: ≥3 (recommended 9–12).

Evidence: results table + short rationale; best config.

Evaluation (TBD)

Metrics: tool-selection accuracy; argument-level F1; end-to-end success (schema-valid + executable); latency (P50/P95).

Baselines: zero-shot (same tools); heuristic keyword baseline.

Artifacts: metrics JSON, predictions JSONL, confusion matrix, per-family bars, (optional) bootstrap CIs.

Error Analysis (TBD)

Failure buckets: wrong tool, wrong args, schema mismatch, multi-tool partial, etc.

3–5 exemplar cases with brief root-cause notes and proposed fixes.

Inference Demo (TBD)

Interface: FastAPI server with a small catalog of mocked/real tools.

Behavior: model outputs structured tool_calls → router executes action.

Docs: how to run locally + example requests; add screenshot/GIF.

Ethics, Limitations, and Risks

Dataset licensing & gating respected; no PII introduced.

Known limits (schema looseness, domain coverage, multi-tool handling).

Safe-guarding notes for production (schema validation, timeouts, auditing).

Reproducibility

Configs & seeds: configs/*.yaml

Data prep: python3 scripts/data_prep_pipeline.py --config configs/data_prep.yaml

Artifacts: data/processed/*, data/quality_report.md

(Later) Training/eval configs and artifact locations

References

xLAM Function-Calling dataset (Salesforce)

Hugging Face datasets, transformers, peft

JSON Schema (Specification)

(Add papers/tools you cite)
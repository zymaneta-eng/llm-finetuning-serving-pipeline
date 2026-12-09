# 🧠 LLM Fine-Tuning (`QLoRA`) & `vLLM` Serving Pipeline (`llm-finetuning-serving-pipeline`)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI 0.110+](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Pydantic v2](https://img.shields.io/badge/Validation-Pydantic%20v2-E92063.svg)](https://docs.pydantic.dev/)
[![License: Proprietary Commercial](https://img.shields.io/badge/License-Proprietary%20Commercial-blue.svg)](#-commercial-licensing--deployment)

> **Public Architecture & Showcase Repository:** This repository presents the architecture, capabilities, and UI/CLI/API previews of the commercial `llm-finetuning-serving-pipeline` package. Source code is maintained privately and provided under a commercial license (see [Commercial Licensing & Deployment](#-commercial-licensing--deployment)).

An end-to-end **MLOps data-curation, QLoRA fine-tuning configuration, live SQLite holdout evaluation, AWQ/GGUF quantization manifest, and OpenAI-compatible `vLLM` serving & load-benchmarking pipeline** written in Python (`3.11+`). Designed for two enterprise tasks—**Text-to-SQL** (`departments` / `employees` analytics) and **Contract Risk Classification** (`LOW_RISK`, `MEDIUM_RISK`, `HIGH_RISK`)—it ships with a lightweight **CPU-safe deterministic execution path** so data hygiene, holdout SQL evaluation, OpenAI-compatible serving contracts, and async load tests run out of the box without a GPU, while emitting ready-to-run `BitsAndBytesConfig` / `LoraConfig` / `SFTTrainer` and `vllm.entrypoints.openai.api_server` configurations for CUDA deployments.

---

## 🎯 Who It Is For

Designed for **MLOps engineers, applied AI teams, and enterprise data platform architects** building domain-adapted open-weights LLM workflows (`Meta-Llama-3.1-8B-Instruct` / `Qwen-2.5-7B`):
- Standardize **instruction dataset cleaning, SHA-256 deduplication, and `1–5` rubric filtering** before spending GPU hours.
- Verify **Text-to-SQL Execution Accuracy against a live SQLite database** and **Macro Precision / Recall / F1** on holdout contract clauses in CI.
- Validate downstream client integrations against an **OpenAI-compatible `/v1/models` and `/v1/chat/completions` FastAPI gateway** and measure concurrency latency distributions via `httpx.ASGITransport` or `Locust`.

---

## ✨ Key Features

- **ChatML & ShareGPT Dataset Formatter + Rubric Judge (`dataset.py`, `synthesizer.py`)**:
  - `DatasetFormatter` normalizes whitespace, drops underspecified pairs, deduplicates via SHA-256 task/instruction/response fingerprints, and exports both **ChatML** (`<|im_start|>...<|im_end|>`) and **ShareGPT** (`from` / `value`) records (`RawTrainingSample`, `ShareGPTMessage`).
  - `LLMJudgeSynthesizer` scores synthetic Text-to-SQL and Contract Risk candidates on a `1–5` quality rubric (`min_judge_score=4`), rejecting unsafe destructive DDL/DML (`DROP TABLE`, `DELETE FROM`) and non-canonical risk labels while recording a full `JudgedSyntheticSample` audit log.
- **QLoRA 4-Bit `NF4` Configuration Builder & Telemetry Logger (`trainer.py`)**:
  - `QLoRATrainer` (`QLoRAConfigSpec`) generates complete Hugging Face `BitsAndBytesConfig` (`nf4`, double quantization, `bfloat16`), PEFT `LoraConfig` (`r=16`, `alpha=32`, `dropout=0.05` across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), and TRL `SFTTrainer` arguments (`flash_attention_2`, gradient checkpointing, `paged_adamw_8bit`, cosine schedule).
  - Writes `adapter_config.json` and 6-step convergence telemetry (`wandb_mlflow_metrics.jsonl` with integer `compute_cost_micro_usd`), optionally streaming metrics to live Weights & Biases when `WANDB_API_KEY` and `wandb` are present.
- **Live SQLite Execution-Accuracy & Macro-F1 Holdout Evaluator (`evaluator.py`)**:
  - `HoldoutEvaluator` seeds an in-memory SQLite enterprise schema (`departments`, `employees`), executes ground-truth, base-model, and adapter SQL queries, compares result row sets (`50.00% -> 100.00%` on the 4-query holdout fixture), and computes 3-class Macro Precision, Recall, and F1 (`0.5556 -> 1.0000` on the 6-clause holdout fixture).
- **AWQ & GGUF Quantization Manifest Generator (`quantizer.py`)**:
  - `LoRAQuantizer` emits validated `QuantizedArtifactManifest` JSON specs for 4-bit `AWQ_INT4_GEMM` (`16.08 GB -> 4.65 GB`, `-71.1%` footprint) and `GGUF_Q4_K_M` (`16.08 GB -> 4.92 GB`, `-69.4%` footprint) with `bits=4`, `group_size=128`, and `zero_point=True`.
- **OpenAI-Compatible `vLLM` Gateway & Async Load Benchmark (`serving.py`, `benchmark_load.py`, `locustfile.py`)**:
  - `VLLMServingConfig.to_vllm_cli_args()` generates exact `vllm.entrypoints.openai.api_server` launch flags (`--quantization awq`, `--block-size 16`, `--gpu-memory-utilization 0.92`, `--max-num-seqs 256`, `--max-num-batched-tokens 8192`, `--enable-prefix-caching`).
  - FastAPI serving gateway exposes `GET /health`, `GET /v1/models`, and `POST /v1/chat/completions` (plus `GET /` -> `/docs` redirect), accompanied by `run_async_load_benchmark()` (`concurrency=16`, `total_requests=32`, reporting `mean_ttft_ms`, `P50`/`P95`/`P99` latency, and `TPS`) and a `Locust` load profile (`VLLMChatCompletionUser`).

---

## 🏗 System Architecture

```mermaid
flowchart LR
    subgraph DataPrep["1. Data Curation (dataset.py & synthesizer.py)"]
        SEED["DEFAULT_SEED_SAMPLES\n+ Synthetic Candidates"] --> JUDGE["LLMJudgeSynthesizer\n(1-5 Rubric Filter >= 4)"]
        JUDGE --> FMT["DatasetFormatter\nSHA-256 Dedup -> ChatML & ShareGPT"]
    end

    subgraph TrainEval["2. QLoRA Spec & Holdout Eval (trainer.py & evaluator.py)"]
        FMT --> TRN["QLoRATrainer (QLoRAConfigSpec)\nadapter_config.json + wandb_mlflow_metrics.jsonl"]
        TRN --> EVAL["HoldoutEvaluator\nLive In-Memory SQLite SQL Execution\n+ Contract Risk Macro P/R/F1"]
    end

    subgraph QuantServe["3. Quantization & Serving (quantizer.py, serving.py, benchmark_load.py)"]
        EVAL --> QNT["LoRAQuantizer\nAWQ_INT4_GEMM & GGUF_Q4_K_M Manifests"]
        QNT --> SRV["FastAPI OpenAI-Compatible Gateway\n(/health, /v1/models, /v1/chat/completions)"]
        SRV --> LOAD["run_async_load_benchmark() &\nLocust (VLLMChatCompletionUser)"]
    end
```

---

## 🔄 End-to-End Pipeline Execution Sequence

```mermaid
sequenceDiagram
    autonumber
    participant CLI as cli.py (--run-pipeline)
    participant Judge as LLMJudgeSynthesizer
    participant Fmt as DatasetFormatter
    participant Train as QLoRATrainer
    participant Eval as HoldoutEvaluator (SQLite)
    participant Quant as LoRAQuantizer
    participant Bench as run_async_load_benchmark

    CLI->>Judge: synthesize_and_filter(min_judge_score=4)
    Judge-->>CLI: 2 accepted samples, 2 rejected (DROP TABLE & invalid label)
    CLI->>Fmt: clean_and_deduplicate(seed + accepted)
    Fmt-->>CLI: ChatML & ShareGPT records (6 deduplicated samples)
    CLI->>Train: run_training(chatml_data, artifacts/llama3_8b_qlora_adapter)
    Train-->>CLI: TrainingRunSummary + adapter_config.json + metrics JSONL
    CLI->>Eval: evaluate_base_vs_lora()
    Eval-->>CLI: HoldoutComparisonReport (SQL accuracy 0.5 -> 1.0, Macro F1 0.5556 -> 1.0)
    CLI->>Quant: merge_and_quantize(AWQ_INT4_GEMM & GGUF_Q4_K_M)
    Quant-->>CLI: QuantizedArtifactManifest JSON files
    CLI->>Bench: 32 async requests @ concurrency=16 via ASGITransport
    Bench-->>CLI: LoadBenchmarkResult (TTFT, P50/P95/P99 latency, TPS)
```

---

## 🌐 OpenAI-Compatible FastAPI Endpoints (`serving.py`)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Redirects automatically to interactive Swagger UI (`/docs`). |
| `GET` | `/health` | Returns `{"status": "ok", "engine": "vllm_paged_attention", "config": ...}` with full `VLLMServingConfig`. |
| `GET` | `/v1/models` | OpenAI-compatible model listing (`llama-3.1-8b-enterprise-sql-awq`, `quantization: "awq"`). |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completion endpoint returning `choices`, token `usage`, and `vllm_metrics` (`ttft_ms`, KV-cache %, batch size). |

---

## 🚀 Quick Start (Licensed Package Deployment)

> The commands below apply after receiving access to the licensed source package or private repository. This public repository contains documentation and visual previews only.

### 1. Set Up Environment & Install Dependencies

From the root directory of the delivered source package:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Run the Full 5-Stage MLOps Pipeline via CLI

```bash
# Runs Data Curation -> QLoRA Spec & Telemetry -> SQLite Holdout Eval -> AWQ/GGUF Manifests -> Async Load Benchmark:
python -m llm_finetuning_serving_pipeline.cli --run-pipeline --artifacts-dir artifacts
```

### 3. Launch the OpenAI-Compatible Serving Gateway

```bash
# Swagger UI available at http://127.0.0.1:8000/docs
uvicorn llm_finetuning_serving_pipeline.serving:app --host 127.0.0.1 --port 8000
```

### 4. Run with Docker Compose (CUDA Base Image)

```bash
# Exposes vllm_server on host port 8003 (-> container 8000) and runs mlops_trainer
docker compose up --build
```

---

## ⚙️ Configuration & Environment Variables

The CPU-safe reference pipeline runs with zero mandatory environment variables. Optional runtime variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `WANDB_API_KEY` | unset | When set (with `wandb` installed), `QLoRATrainer.run_training()` logs training step metrics to Weights & Biases (`project="llm-finetuning-serving-pipeline"`). |
| `CUDA_VISIBLE_DEVICES` | `0` _(in `docker-compose.yml`)_ | Target GPU device index inside the `nvidia/cuda:12.1.1-devel-ubuntu22.04` container. |

---

## 🧪 Running Tests & Linter

```bash
pytest -v
ruff check src tests locustfile.py
```

---

## 📌 Execution Scope: CPU Reference Path vs. Live GPU Stack

- **Deterministic CPU Simulation Path (Included Out of the Box)**: `dataset.py`, `synthesizer.py`, `evaluator.py` (real SQLite query execution and Macro-F1 math), `serving.py` (FastAPI contract simulator), and `benchmark_load.py` (`httpx.ASGITransport`) run on any CPU host in seconds with only `fastapi`, `uvicorn`, `pydantic`, and `httpx`. `QLoRATrainer` and `LoRAQuantizer` emit the exact Hugging Face / PEFT / TRL config files, reference convergence logs, and AWQ/GGUF manifests rather than running multi-hour CUDA tensor training during CI.
- **GPU Execution Binding (Turnkey Deployment)**: Installing GPU wheels (`torch`, `transformers`, `peft`, `trl`, `bitsandbytes`, `autoawq`, `vllm`) and binding `QLoRATrainer.build_huggingface_configs()` and `VLLMServingConfig.to_vllm_cli_args()` to dedicated A10G/A100/H100 workers is provided during enterprise integration.

---

## 🖼️ User Interface & System Preview

*Captured directly from the FastAPI OpenAI-compatible serving gateway, CLI pipeline runner, and automated pytest suite.*

![FastAPI Swagger UI showing vLLM High-Throughput OpenAI-Compatible Serving Gateway endpoints](screenshots/03_api_docs.png)

![Swagger UI execution of POST /v1/chat/completions returning Text-to-SQL completion, token usage, and vllm_metrics](screenshots/03_api_call1_post-v1-chat-completions.png)

![Automated test suite output: 9 pytest checks passing](screenshots/01_tests.png)

All screenshots (5): [screenshots/](screenshots/README.md)

---

## 💼 Commercial Licensing & Deployment

This production module is developed and maintained by **Nataliia Zyma**.

The core engine is closed-source proprietary software available for **commercial licensing**, **custom enterprise integration**, or **turnkey business deployment**:
- **Direct Email:** [`zymaneta@gmail.com`](mailto:zymaneta@gmail.com)
- **GitHub:** [@zymaneta-eng](https://github.com/zymaneta-eng)
- **Turnkey Integration:** Full setup with your existing infrastructure, custom business rules, and SLA monitoring within 48–72 hours.
- **SLA & Response:** Enterprise inquiries are reviewed and answered within 2–4 business hours.

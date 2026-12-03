# CardioAgent-Ops Architecture

This document describes the system topology, request lifecycle, data/MLOps flow, security boundaries, and deliverable mapping for **CardioAgent-Ops**. For exact HTTP/JSON schemas, see [`docs/CONTRACTS.md`](CONTRACTS.md).

---

## 1. Deployment Topology

All services run as non-root containers on a shared Docker bridge network (`docker-network`) defined in [`docker-compose.yml`](../docker-compose.yml):

| Service | Folder | Port | Python | Role |
|---|---|---|---|---|
| **api-gateway** | `api-gateway/` | `8000` | 3.11 | Public FastAPI entry point, clinician dashboard, WAV/prompt guardrails, optional API key, rate limiting, SSE proxy |
| **agent-orchestrator** | `agent-orchestrator/` | `8001` | 3.11 | LangGraph 3-agent `StateGraph` (`AudioAgent -> KnowledgeRAG-Agent -> ReasoningLLM-Agent`), output guardrails |
| **audio-engine** | `audio_engine/` | `8002` | 3.13 | Deterministic 2000 Hz preprocessing, 1D/2D feature extraction, ONNX Runtime serving, 5-model benchmark |
| **vector-db** | `vector-db/` | `6333` | 3.13 | Qdrant store, FastEmbed (`BAAI/bge-small-en-v1.5`) dense embeddings, Parent Document Retrieval, cross-encoder reranking |
| **llm-server** | `llm-server/` | `11434` | 3.11 | OpenAI-compatible `/v1/chat/completions` (`grounded` offline fallback or `ollama` proxy) |
| **mlflow-server** | `mlflow-server/` | `5000` | 3.11 | MLflow Tracking Server (SQLite backend + HTTP artifact proxy + Model Registry) |
| **ollama** *(optional profile)* | — | `11435` | — | Optional quantized GGUF runner (`docker compose --profile ollama up -d`) |
| **Airflow** *(optional profile)* | `orchestration/airflow/` | `8080` | 3.13 | Manual staged training DAG with shared feature preparation, five named model tasks, validation selection, held-out evaluation, and candidate checks |

Persistent Docker volumes: `mlflow_data`, `qdrant_data`, `hf_cache`, and `ollama_data`; optional Airflow adds `airflow_logs`, `airflow_postgres_data`, and `airflow_torch_cache`.

The gateway UI has three views: a recording-first analysis page with a local waveform preview, an aggregate benchmark report view, and a service-flow explainer. The report API reads completed report bundles from a read-only candidate-directory mount and serves only aggregate JSON plus an allowlist of generated charts.

---

## 2. Request Lifecycle (`POST /analyze_pcg` & `/analyze_pcg/stream`)

```text
Clinician / Client
  │
  ▼ POST /analyze_pcg (WAV + optional prompt)
api-gateway (:8000)
  ├─ 1. Optional X-API-Key check + sliding-window rate limit
  ├─ 2. WAV header/size check (RIFF/WAVE, 16-bit PCM, <= max size)
  ├─ 3. Prompt guardrails: length, control chars, PII rejection, injection check
  │
  ▼ POST /api/v1/orchestrate
agent-orchestrator (:8001)
  ├─ Node 1: AudioAgent ──────────► POST audio-engine:8002/predict
  │                                  └─ Resample 2000 Hz -> 2s/1s windows -> quality gate -> ONNX inference
  │                                  └─ Best-effort MLflow telemetry (SHA-256 + metrics, no raw audio)
  ├─ Node 2: KnowledgeRAG-Agent ───► POST vector-db:6333/search
  │                                  └─ Dense top-20 -> collapse to parent pages -> cross-encoder rerank -> top-3
  │                                  └─ Scan retrieved text for prompt injection; wrap in <retrieved_evidence>
  └─ Node 3: ReasoningLLM-Agent ───► POST llm-server:11434/v1/chat/completions
                                     └─ Validate ClinicalAssessment JSON
                                     └─ Output guardrails: strip definitive diagnosis, cap length, verify citations
                                     └─ Best-effort MLflow orchestration latency telemetry
```

For `POST /analyze_pcg/stream`, `agent-orchestrator` emits SSE events per LangGraph node (`AudioAgent`, `KnowledgeRAG-Agent`, `ReasoningLLM-Agent`, `completed`) and `api-gateway` proxies the stream to the client.

---

## 3. Data & MLOps Lifecycle

1. **Data Engineering (`scripts/data/`):**
   * `build_dataset.py` harmonizes PASCAL/PhysioNet labels (`normal` vs `pathological`), deduplicates by SHA-256, excludes patient/recording label conflicts, and writes a grouped train/val/test manifest (`data/processed/manifest.json`).
   * `rebalance.py` supports class weights, minority oversampling, and deterministic shift/gain/noise augmentation within source splits.
2. **Audio Benchmarking (`audio_engine/training/`):**
   * `train_benchmark.py` trains 5 models (`decision_tree`, `svm_rbf`, `custom_cnn`, `resnet18_transfer`, `transformer_cnn_hybrid`) using the exact same `app/preprocessing.py` and `app/features.py` code as serving (zero train/serve skew).
   * Compares candidates using recording-level validation metrics, evaluates the selected candidate once on the held-out test split, and writes aggregate JSON/Markdown/HTML reports and plots. It selects by **pathological recall on validation**, exports `audio_engine/models/cardio_model.onnx` + `cardio_model_meta.json`, and registers `cardio_pcg_classifier` in the MLflow Model Registry.
3. **LLM Fine-Tuning (`llm_finetuning/`):**
   * `train_qlora.py` runs 4-bit NF4 QLoRA (PEFT + TRL `SFTTrainer`) on `data/cardio_instructions.jsonl` (108 curated cardiology records), logs parameters/loss/adapter artifacts to MLflow, and pairs with `llm-server/Modelfile` for quantized serving.
4. **Optional Airflow orchestration (`orchestration/airflow/`):**
   * The manual `cardio_pcg_training` DAG shows `build_manifest` → `validate_dataset_manifest` → `prepare_features` → `train_decision_tree` → `train_svm_rbf` → `train_custom_cnn` → `train_resnet18_transfer` → `train_transformer_cnn_hybrid` → `select_test_export_report` → `validate_model_candidate`.
   * Shared train/validation features are extracted once before the separate Decision Tree, RBF-SVM, CNN, ResNet-18, and Transformer-CNN tasks; held-out test features are stored separately and opened only by the final evaluation stage.
   * After all model tasks finish, the DAG selects by recording-level validation recall (ties use F1 then ROC-AUC), evaluates the selected model once on the held-out test split, exports ONNX and reports, and validates the candidate bundle.
   * Raw data is mounted read-only in the worker. Only manifest/candidate paths and allowlisted aggregate progress/metrics pass through Airflow task metadata; model promotion remains a separate reviewed action.

---

## 4. Security & Privacy Boundaries

* **No raw audio or PII in logs:** `audio-engine` logs only SHA-256 hashes and acoustic metrics; `api-gateway` rejects emails, phone numbers, dates of birth, and long IDs before downstream calls, and provides `redact_pii()`.
* **Airflow stays local and optional:** the UI is bound to localhost by default; change example credentials and secrets before use. The Compose profile is not a production-hardened Airflow deployment.
* **Training artifacts are isolated:** Airflow writes each benchmark candidate to a run-specific path under gitignored processed data. It does not overwrite the serving model, and XCom excludes manifests and audio data.
* **Untrusted RAG context:** Retrieved chunks are scanned for injection patterns, suspicious hits are dropped, and accepted text is HTML-escaped inside `<retrieved_evidence>` tags.
* **Safe clinical outputs:** Definitive-diagnosis phrasing is withheld and replaced with a review-oriented summary; citations are validated against retrieved evidence IDs.

---

## 5. Deliverable Mapping (Course Specification -> Repository)

| Expected Concept | Repository Location |
|---|---|
| Audio ML/DL + ONNX | `audio_engine/` (`app/`, `training/`, `models/cardio_model.onnx`, `notebooks/01_eda_data_wrangling.ipynb`) |
| Data fusion & rebalancing | `scripts/data/` (`build_dataset.py`, `rebalance.py`, `manifest.py`) |
| RAG engine & vector DB | `vector-db/` (`app/ingest.py`, `app/store.py`, `eval_rag.py`) |
| Multi-agent orchestration | `agent-orchestrator/` (`app/graph.py`, `app/guardrails.py`, `app/schemas.py`) |
| LLM fine-tuning & serving | `llm_finetuning/` (`train_qlora.py`, `data/cardio_instructions.jsonl`) & `llm-server/` |
| API gateway & UI | `api-gateway/` (`app/main.py`, `app/static/`) |
| Docker & CI/CD | `docker-compose.yml`, 6 `Dockerfile`s, `.github/workflows/mlops-ci-cd.yml` |
| Optional MLOps orchestration | `orchestration/airflow/`, Airflow profile in `docker-compose.yml` |

# CardioAgent-Ops

**CardioAgent-Ops** is a containerized, 6-microservice medical decision-support platform for **cardio-acoustic (phonocardiogram / PCG) analysis**. It combines deterministic audio signal processing and ML/DL classification (MLOps), a sovereign medical LLM service, Retrieval-Augmented Generation (RAG) over cardiology guidelines, and a 3-agent LangGraph orchestration layer, governed by MLflow tracking and strict Pydantic validation.

The project follows the ENSIT mini-project specification. The design also adopts the preferred "Advanced RAG" direction from the course architecture: dense embeddings, Parent Document Retrieval, cross-encoder reranking, and top-3 context selection.

---

## Architecture

All six microservices communicate over an internal Docker bridge network named `docker-network` (see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for request lifecycle, security boundaries, and deliverable mapping).

```text
[ Client / Clinician ]
         │
         ▼ (HTTP :8000)
┌─────────────────┐
│   api-gateway   │  FastAPI + input guardrails + SSE
└────────┬────────┘
         │ (POST /api/v1/orchestrate)
         ▼
┌────────────────────────────────────────────────────────┐
│                   agent-orchestrator                   │  LangGraph StateGraph
│   AudioAgent -> KnowledgeRAG-Agent -> ReasoningLLM-Agent│
└──────┬──────────────────────┬───────────────────┬──────┘
       │                      │                   │
       ▼ (HTTP :8002)         ▼ (HTTP :6333)      ▼ (HTTP :11434)
┌──────────────┐       ┌─────────────┐     ┌──────────────┐
│ audio-engine │       │  vector-db  │     │  llm-server  │
│  ONNX + MFCC │       │ Qdrant RAG  │     │ OpenAI-compat│
└──────┬───────┘       └─────────────┘     └──────┬───────┘
       │                                           │
       └──────────────► ┌───────────────┐ ◄────────┘
                        │ mlflow-server │
                        │ tracking + UI │
                        └───────────────┘
```

---

## Services

| Service | Folder | Port | Status | Responsibility |
|---|---|---|---|---|
| **api-gateway** | `api-gateway/` | `8000` | Implemented | Public entry point, WAV/prompt guardrails, API key, rate limiting, SSE proxy, clinician dashboard |
| **agent-orchestrator** | `agent-orchestrator/` | `8001` | Implemented | LangGraph 3-agent pipeline, RAG integration, Pydantic output validation, telemetry |
| **audio-engine** | `audio_engine/` | `8002` | Implemented | 2000 Hz preprocessing, MFCC/ZCR/Mel features, ONNX Runtime inference, 5-model benchmark |
| **vector-db** | `vector-db/` | `6333` | Implemented | Qdrant storage, dense embeddings, PDF chunking, parent retrieval, cross-encoder reranking |
| **llm-server** | `llm-server/` | `11434` | Implemented (grounded default) | OpenAI-compatible chat completions, SSE streaming, Ollama proxy, deterministic offline fallback |
| **mlflow-server** | `mlflow-server/` | `5000` | Implemented | Experiment tracking, SQLite backend, HTTP artifact proxy, Model Registry |

---

### Runtime versions

Docker images use **Python 3.11** for `api-gateway`, `agent-orchestrator`, `llm-server`, and `mlflow-server`, and **Python 3.13** for `audio_engine` and `vector-db`. GitHub Actions mirrors these versions.

## Quick start

```bash
cp .env.example .env
docker compose up --build
```

Open the dashboard at <http://localhost:8000> and the MLflow UI at <http://localhost:5000>.

Health checks:

```bash
curl http://localhost:8000/health
curl http://localhost:8001/health
curl http://localhost:8002/health
curl http://localhost:5000/health
curl http://localhost:6333/health
curl http://localhost:11434/health
```

---

## End-to-end example

```bash
curl -X POST http://localhost:8000/analyze_pcg \
  -F "file=@api-gateway/wav_samples/file_example_WAV_1MG.wav" \
  -F "prompt=Patient reports exertional dyspnea and a systolic murmur"
```

Streaming variant:

```bash
curl -N -X POST http://localhost:8000/analyze_pcg/stream \
  -F "file=@api-gateway/wav_samples/file_example_WAV_1MG.wav"
```

The response follows [`docs/CONTRACTS.md`](docs/CONTRACTS.md): acoustic classification, retrieved clinical evidence, structured assessment, and per-service latency telemetry.

---

## Audio engine and 5-model benchmark

The audio pipeline is deterministic and shared by training and serving (`audio_engine/app/preprocessing.py`, `features.py`) to prevent train/serve skew:

- Mono 16-bit PCM WAV, resampled to **2000 Hz**.
- 2.0 s sliding windows with 1.0 s hop.
- RMS/clipping/silence quality gate.
- 1D features: MFCC, delta-MFCC, ZCR, RMS.
- 2D features: standardized log-Mel spectrograms.

Five algorithms are benchmarked under MLflow:

1. Decision Tree
2. RBF-SVM
3. Custom 2D CNN
4. ResNet-18 transfer learning
5. Transformer-CNN hybrid

The best model is selected by **pathological Recall** and exported to ONNX.

Committed deliverable (`audio_engine/models/cardio_model_meta.json`):

```json
{
  "name": "svm_rbf",
  "version": "0.1.0",
  "feature_type": "1d",
  "threshold": 0.5,
  "recall_pathological": 0.9041,
  "f1_pathological": 0.8823,
  "roc_auc": 0.9133
}
```

Run the benchmark:

```bash
cd audio_engine
python training/train_benchmark.py --data-dir ../data/ourdataset/ourdataset/train
```

---

## Data engineering and reproducibility

`scripts/data/` turns heterogeneous PCG sources into one auditable manifest.

```bash
# Build from the pre-merged local dataset
python -m scripts.data.build_dataset \
  --source ourdataset:data/ourdataset/ourdataset/train \
  --output data/processed/manifest.json

# Or fuse the original PASCAL and PhysioNet roots
python -m scripts.data.build_dataset \
  --source pascal:data/raw/PASCAL \
  --source physionet:data/raw/PhysioNet \
  --metadata-csv data/raw/labels.csv \
  --output data/processed/manifest.json
```

The builder:

- Harmonizes labels (`normal`, `abnormal`/`pathological`/`murmur` -> `pathological`; `other`/`noisy` are excluded).
- Reads optional `path,label,patient_id` metadata for datasets without class folders.
- Validates WAV format and duration, and records `n_windows_2s` / `n_windows_5s`.
- Deduplicates recordings by SHA-256.
- Detects patient/recording label conflicts and excludes them by default.
- Assigns grouped train/val/test splits so windows from one recording never cross splits.

Current merged-dataset result: **3,725 kept** (2,875 normal / 850 pathological), **59 skipped** (57 too short, 2 label conflicts), **0 duplicates**, splits **train 2,608 / val 559 / test 558**.

Rebalance strategies:

```bash
python -m scripts.data.rebalance --manifest data/processed/manifest.json --strategy weights
python -m scripts.data.rebalance --manifest data/processed/manifest.json --strategy oversample
python -m scripts.data.rebalance --manifest data/processed/manifest.json --strategy augment
```

Training can consume the manifest directly:

```bash
cd audio_engine
python -m training.train_benchmark --manifest ../data/processed/manifest.json
```

## Advanced RAG pipeline

`vector-db` implements the preferred Advanced RAG flow:

```text
PDF / guideline corpus
  -> page/section parent documents
  -> overlapping child chunks
  -> dense embeddings (FastEmbed BAAI/bge-small-en-v1.5, 384-d, ONNX)
  -> Qdrant cosine search
  -> Parent Document Retrieval (deduplicate children by parent)
  -> cross-encoder reranking (cross-encoder/ms-marco-MiniLM-L-6-v2)
  -> top-3 context for the ReasoningLLM-Agent
```

Because the acoustic classifier is binary (normal vs pathological), the orchestrator expands the pathological query with common valvular murmur terms. This prevents lexical collisions such as the normal-S1/S2 guideline containing the phrase "without pathological murmurs" and outranking the relevant pathology.

Configuration (see `.env.example`):

| Variable | Default in Compose | Purpose |
|---|---|---|
| `EMBEDDING_BACKEND` | `fastembed` | `fastembed` for ONNX dense embeddings; `hash` for offline tests; `sentence-transformers` optional |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense embedding model |
| `PARENT_RETRIEVAL` | `true` | Return full parent page/section after child hits |
| `RERANK_ENABLED` | `true` | Cross-encoder reranking |
| `RERANK_BACKEND` | `fastembed` | Reranker implementation |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Reranker model |
| `RERANK_CANDIDATES` | `20` | Vector candidates passed to the reranker |

The service automatically falls back to the offline feature-hash embedder (and disables reranking) if FastEmbed is unavailable, so tests and CI run without network access.

> First start: `vector-db` downloads two small ONNX models (embedder + reranker) and caches them in the `hf_cache` volume. Startup can take 2-10 minutes on a slow connection; the Docker healthcheck allows a 600 s start period.

### Retrieval evaluation

```bash
cd vector-db
python eval_rag.py
python eval_rag.py --backend fastembed --include-pdfs --rerank
```

Measured on the 12-question set in `vector-db/tests/eval_questions.json`:

| Configuration | Corpus | Recall@3 | MRR | Mean top-1 score |
|---|---|---|---|---|
| Hash + parent retrieval (offline) | 7 seed guidelines | 1.000 | 1.000 | 0.428 |
| FastEmbed dense + parent retrieval + reranker | 115 chunks (seeds + 2 ESC PDFs) | 1.000 | 1.000 | 0.897 |

---

## Security and privacy

- WAV validation: emptiness, size, RIFF/WAVE, 16-bit PCM, duration.
- Prompt guardrails: length, control characters, **PII rejection** (emails, phone numbers, dates of birth, long identifiers), and prompt-injection detection after URL-decoding and whitespace normalization.
- **Untrusted evidence handling:** retrieved guideline text is scanned for injection patterns, suspicious hits are dropped, and accepted evidence is escaped and wrapped in `<retrieved_evidence>` tags before reaching the LLM. The dashboard renders evidence with `textContent`, avoiding HTML injection from guideline text.
- **Output guardrails:** `ClinicalAssessment` is validated, definitive-diagnosis phrases are withheld and replaced with a safe review message, summaries are length-capped, and citations must reference retrieved evidence IDs.
- Optional API-key authentication and sliding-window rate limiting.
- Pydantic v2 validation at every inter-service boundary.
- Privacy: `redact_pii()` is available for logs; normal logs contain only SHA-256 hashes and acoustic metrics, never raw audio or patient-identifying filenames.
- No external LLM/API calls in the default configuration; the stack stays local.
- The rate limiter is in-memory and per replica; a shared Redis-backed limiter is required for multi-replica production.

---

## Testing

Each service ships offline tests using synthetic audio and mocked downstreams. Run them with `python -m pytest` (not bare `pytest`) so the service directory is on `sys.path` and `app` imports resolve.

```bash
cd api-gateway && .venv/Scripts/python -m pytest -q
cd agent-orchestrator && .venv/Scripts/python -m pytest -q
cd audio_engine && .venv/Scripts/python -m pytest -q
cd llm-server && .venv/Scripts/python -m pytest -q
cd vector-db && .venv/Scripts/python -m pytest -q
cd llm_finetuning && python -m pytest -q
python -m pytest -q scripts/data/tests
```

Current result: **68 passed** (api 16, orchestrator 11, audio 18, llm 5, vector 9, finetuning 1, data scripts 8).

CI enforces coverage floors: api-gateway 85%, agent-orchestrator 85%, audio_engine 85%, llm-server 85%, vector-db 80%, llm_finetuning 40%, and data scripts 70%.

Lint:

```bash
cd <service> && python -m ruff check app tests
```

### MLflow smoke test

```powershell
$env:PYTHONIOENCODING="utf-8"
python mlflow-server/tests/smoke_test.py --uri http://localhost:5000
```

Verified: parameter, metric, and artifact-proxy persistence all pass.

CI (`.github/workflows/mlops-ci-cd.yml`) runs Ruff and Pytest with coverage per service, the LLM fine-tuning tests, the data-engineering script tests, and a Docker end-to-end job. The end-to-end job builds all 6 images with GitHub Actions layer caching, starts the stack, waits for every health check, runs the MLflow smoke test inside the container, and calls `/analyze_pcg`.

---

## Repository layout

```text
api-gateway/            FastAPI public gateway + static dashboard
agent-orchestrator/     LangGraph 3-agent orchestration
audio_engine/           preprocessing, features, training, ONNX serving
vector-db/              Qdrant store, ingestion, Advanced RAG, evaluation
llm-server/             OpenAI-compatible LLM serving
mlflow-server/          MLflow tracking server
llm_finetuning/         QLoRA script + medical instruction dataset
scripts/data/           reproducible manifest builder + rebalancing
docs/ARCHITECTURE.md   system topology, request lifecycle, deliverable map
docs/CONTRACTS.md       inter-service HTTP/JSON contracts
docs/ROADMAP.md         remaining work and priorities
audio_engine/docs/LEARNING.md  design trade-offs
docker-compose.yml      6-service local deployment (+ optional ollama profile)
```

---

## Known limitations and next steps

- **LLM serving default:** `llm-server` defaults to the deterministic `grounded` backend so Docker Compose and CI run offline without GPU dependencies. To serve a quantized GGUF model via Dockerized Ollama, start with `docker compose --profile ollama up -d`, load `llm-server/Modelfile`, and set `LLM_BACKEND=ollama`.
- **QLoRA training scope:** `llm_finetuning/train_qlora.py` and the 108-record `cardio_instructions.jsonl` dataset target `Qwen/Qwen2.5-1.5B-Instruct` for 6 GB VRAM GPUs (or `Qwen/Qwen2.5-7B-Instruct` on larger GPUs); GGUF conversion/merging for Ollama is an explicit post-training step.
- **MLflow Model Registry & telemetry:** `train_benchmark.py` registers `cardio_pcg_classifier` in the MLflow Model Registry, and `audio-engine` / `agent-orchestrator` emit best-effort anonymized telemetry when `MLFLOW_TELEMETRY_ENABLED=true`.
- **Raw datasets are gitignored.** The build/rebalance scripts are part of the repository, but the original PASCAL/PhysioNet roots and merged `data/` folder are local; regenerate the manifest with `python -m scripts.data.build_dataset`.
- **Remaining Phase 6 evaluation items:** a consolidated 5-model latency/memory/VRAM benchmark table and an automated clinical-safety / answer-faithfulness evaluation set are still open.

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the phased finish plan.

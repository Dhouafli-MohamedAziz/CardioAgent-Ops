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

For the local Kubernetes baseline and privacy-limited optional LangSmith telemetry, see [Kubernetes and LangSmith deployment](docs/DEPLOYMENT_KUBERNETES_LANGSMITH.md).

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

After an analysis completes, use **Ask about this recording** to submit a follow-up question. Each question reuses the selected WAV and clinical context and runs a fresh audio, retrieval, and LLM pass; conversation history is not retained. The gateway applies the same prompt safety checks to questions. Free-form answers require a generative backend such as Ollama (`LLM_BACKEND=ollama`); the default `grounded` backend is deterministic and is intended for offline/CI operation.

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

### Optional Apache Airflow training workflow

Airflow is an optional, local-development orchestration profile. It does not
participate in clinical request handling and does not automatically replace the
serving model. The profile uses Apache Airflow 3.4.0, a dedicated Postgres
metadata database, Redis/Celery workers, and a separate training virtual
environment based on the audio engine's pinned training requirements.

Copy `.env.example` to `.env`, change the local Airflow passwords/secrets, then
set `AIRFLOW_FERNET_KEY` to a generated key (for example,
`python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`),
then start the profile:

```powershell
docker compose --profile airflow up --build -d
```

Open <http://localhost:8080>, sign in with the Airflow admin credentials from
`.env`, unpause `cardio_pcg_training`, and trigger it manually. The default
source is the local merged dataset under `data/ourdataset/`; it is mounted
read-only into the task worker. Manifests and run-specific candidate artifacts
are written under the gitignored `data/processed/airflow/` directory. Only
aggregate class counts and candidate metrics are emitted to task logs; manifest
contents and audio filenames are not passed through XCom.

The workflow builds a manifest, requires both classes, runs the five-model
benchmark, records the run in MLflow, and checks that the candidate model,
metadata, and report agree. It uses CPU-friendly, non-pretrained initialization
by default; set `CARDIO_USE_PRETRAINED=true` only when model weights are
available. A validated candidate remains in its run directory; promotion to
`audio_engine/models/` is deliberately a separate, reviewed operation.

#### What to expect after triggering a run

In the Airflow Grid view, `build_manifest` runs first, followed by
`train_benchmark`, then `validate_model_candidate`. The benchmark trains five
models for the configured number of epochs (8 by default) on CPU, so it can
take a while. Its subprocess output is intentionally captured rather than
streamed to task logs to keep recording-level details out of Airflow; a quiet
log while `train_benchmark` is marked running is expected. Avoid clearing or
triggering another run while it is active.

After all three tasks succeed, the manifest and candidate artifacts are under
`data/processed/airflow/manifests/` and
`data/processed/airflow/candidates/`, respectively. Each run uses an opaque
subdirectory. Benchmark metrics are also recorded in MLflow at
<http://localhost:5000>. A successful candidate does not replace the serving
model.

If `train_benchmark` fails, the candidate is not produced and its in-memory
training progress cannot be resumed. Review that run's model statuses in
MLflow, then trigger a new DAG run to repeat the benchmark. Airflow task errors
report the exception type without logging record paths or identifiers.

Configure the worker with `CARDIO_DATASET_SOURCE`, `CARDIO_DATASET_NAME`,
`CARDIO_TRAIN_EPOCHS`, `CARDIO_MANIFEST_ROOT`, and
`CARDIO_CANDIDATE_ROOT` in `.env`. The dataset source must be a container path;
to use a different host folder, update the worker's read-only data bind mount
in `docker-compose.yml` as well. This Compose profile is for local development,
not a production Airflow deployment. Airflow's database, broker, admin
credentials, logs, and volumes are separate from MLflow.

## Report figures

The report/defense figures are in [`docs/figures/`](docs/figures/) as PNG + PDF:
architecture, data/training pipeline, Advanced RAG, data quality, 5-model
benchmark, confusion matrix/ROC, QLoRA loss, RAG evaluation, multi-agent flow,
and CI/CD pipeline.

```bash
python docs/figures/generate_figures.py
```

See [`docs/figures/README.md`](docs/figures/README.md) for the figure list and
caveats (the benchmark chart is a subset run; the committed model metrics are
from the full training run).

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
- **Output guardrails:** `ClinicalAssessment` is validated; the direct answer, summary, and actions are checked for definitive diagnoses and unsupported named-condition inferences, length-capped, and replaced with a safe review message when unsafe. Citations must reference retrieved evidence IDs.
- Follow-up requests about unrelated weather or programming topics receive a deterministic scope response instead of being analyzed against the recording or sent to the model.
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
python -m pytest -q orchestration/cardio_airflow/tests
```

The Airflow helper tests use synthetic manifests/artifacts and do not require
Airflow, Docker, the real dataset, or a GPU. The Airflow DAG itself is parsed
and run by the optional Compose deployment.

Current result: **69 passed** (api 16, orchestrator 11, audio 19, llm 5, vector 9, finetuning 1, data scripts 8).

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
orchestration/          optional Airflow DAG and isolated training worker
docs/ARCHITECTURE.md   system topology, request lifecycle, deliverable map
docs/CONTRACTS.md       inter-service HTTP/JSON contracts
docs/ROADMAP.md         remaining work and priorities
audio_engine/docs/LEARNING.md  design trade-offs
docker-compose.yml      6-service deployment (+ optional ollama and airflow profiles)
```

---

## Known limitations and next steps

- **LLM serving default:** `llm-server` defaults to the deterministic `grounded` backend so Docker Compose and CI run offline without GPU dependencies. Ollama no longer accepts the local Safetensors LoRA adapter directly, so merge it first. It is based on `Qwen/Qwen2.5-1.5B-Instruct`:
  ```powershell
  cd llm_finetuning
  .venv/Scripts/python.exe merge_qlora.py
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
  .venv/Scripts/python.exe ..\llama.cpp\convert_hf_to_gguf.py outputs\cardio_qwen_merged `
    --outfile outputs\cardio_qwen_merged.gguf --outtype q8_0 --model-name cardioagent-qwen-1.5b
  cd ..
  ```
  This downloads the base model if it is not cached, merges the adapter, and converts the model to Q8 GGUF under the gitignored `llm_finetuning/outputs/`. To serve that model with Ollama, set `LLM_BACKEND=ollama` and `DEFAULT_MODEL=cardioagent-qwen-1.5b` in `.env`, then run:
  ```powershell
  docker compose --profile ollama up -d
  docker compose exec ollama ollama create cardioagent-qwen-1.5b -f /Modelfile
  docker compose restart llm-server
  ```
  Compose mounts the GGUF model read-only into Ollama. The adapter and merged weights are local artifacts and are not committed.
- **QLoRA training scope:** `llm_finetuning/train_qlora.py` and the 108-record `cardio_instructions.jsonl` dataset target `Qwen/Qwen2.5-1.5B-Instruct` for 6 GB VRAM GPUs (or `Qwen/Qwen2.5-7B-Instruct` on larger GPUs); GGUF conversion/merging for Ollama is an explicit post-training step.
- **MLflow Model Registry & telemetry:** `train_benchmark.py` registers `cardio_pcg_classifier` in the MLflow Model Registry, and `audio-engine` / `agent-orchestrator` emit best-effort anonymized telemetry when `MLFLOW_TELEMETRY_ENABLED=true`.
- **Raw datasets are gitignored.** The build/rebalance scripts are part of the repository, but the original PASCAL/PhysioNet roots and merged `data/` folder are local; regenerate the manifest with `python -m scripts.data.build_dataset`.
- **Remaining Phase 6 evaluation items:** a consolidated 5-model latency/memory/VRAM benchmark table and an automated clinical-safety / answer-faithfulness evaluation set are still open.

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the phased finish plan.

# CardioAgent-Ops — Plan to Finish the Project

Status: working plan
Last updated: 2026-12-02
Owner: project team

**Progress (2026-12-02):** Phases 0, 1, 2, 3, 4, 5, and 7 are implemented (with QLoRA fine-tuning running on RTX 3050 6 GB). Phase 6 (consolidated latency/VRAM report & clinical-safety eval set) and answer-faithfulness checks remain.

- Phase 0: README refreshed, 44+ tests passing, all 6 containers healthy,
  MLflow smoke test passed, and an end-to-end `/analyze_pcg` request verified.
- Phase 1: MLflow Model Registry (`cardio_pcg_classifier`) wired into
  `train_benchmark.py`, anonymized MLflow REST telemetry added to
  `audio_engine` and `agent-orchestrator`, `cardio_instructions.jsonl` expanded
  to 108 records, `llm_finetuning/requirements.txt` pinned, `train_qlora.py`
  adapted for 6 GB VRAM (`Qwen/Qwen2.5-1.5B-Instruct`), and optional `ollama`
  Compose profile added.
- Phase 7: `docs/ARCHITECTURE.md` created, stale `README.md` limitations
  updated, and `LEARNING.md` trade-offs completed.
- Phase 2: FastEmbed dense embeddings, parent retrieval, cross-encoder
  reranking, and `eval_rag.py` (Recall@3 = 1.000, MRR = 1.000).
- Phase 3: `scripts/data/build_dataset.py` + `rebalance.py` + manifest-driven
  training + updated notebook. Current merged dataset: 3,725 kept, 59 skipped
  (57 too short, 2 label conflict), 0 duplicates, splits 2,608/559/558, grouped
  by recording/patient id.
- Phase 4: PII rejection/redaction, URL/whitespace-normalized injection
  detection, untrusted-evidence scanning + tagged wrapping, output
  sanitization (definitive-diagnosis refusal, length cap, citations), and
  offline tests. Live checks: PII/injection prompts return 422, normal requests
  return evidence citations, no PII in logs.
- Phase 5: CI covers all runnable services, per-service coverage floors
  (api 85, orchestrator 85, audio 85, llm 85, vector 80, finetuning 40,
  data scripts 70), and a docker-e2e job that builds with GHA layer cache,
  waits for all health checks, runs the MLflow smoke test, and calls
  `/analyze_pcg`. Python 3.11/3.13 split documented.

---

## 1. Purpose and assumptions

This document is the execution plan for finishing CardioAgent-Ops. It is based on:

- The official mini-project PDF (`Mini Projet 2026-2027.pdf`) as the acceptance baseline.
- The professor's whiteboard architecture (`ai_document_assistant_architecture.md`) as the **preferred** design direction, not a strict contract. Where it conflicts with the PDF, the PDF wins; where it extends the PDF, we adopt it when time allows.
- A verified audit of the current repository (tests, Docker config, ONNX model, RAG index).

**Deadline assumption:** the PDF lists **03 December 2026** as the submission date. The plan is therefore split into:

- **Track A (must ship before submission):** items that make the existing system credible, runnable, and defensible.
- **Track B (after submission / if extra time):** quality and depth items from the professor's architecture.

If the real deadline is later, do Track A first, then Track B in order.

---

## 2. Verified baseline (initial audit)

> This table is the initial audit snapshot taken before Phases 0, 2, 3, and 4
> were implemented. See the progress block at the top for the current status.



| Area | Status | Evidence |
|---|---|---|
| 6 microservices | Working | all folders implemented, `docker compose config` exit 0 |
| Audio preprocessing | Working | 2000 Hz resample, 2 s/1 s windows, MFCC/ZCR/RMS/log-Mel |
| 5 ML/DL algorithms | Working | Decision Tree, RBF-SVM, custom CNN, ResNet-18, Transformer-CNN |
| MLflow benchmark + ONNX export | Working | best model selected by pathological Recall; model + meta committed |
| ONNX serving | Working | `svm_rbf`, recall 0.904, F1 0.882, AUC 0.913; loads and predicts |
| API gateway | Working | WAV validation, API key, rate limit, prompt-injection regex, SSE |
| LangGraph 3-agent pipeline | Working | AudioAgent -> KnowledgeRAG-Agent -> ReasoningLLM-Agent |
| Vector DB + RAG | Working | 110 docs indexed (6 seed + 104 PDF chunks), top-3 search correct |
| LLM server | Partial | OpenAI-compatible endpoint, but defaults to deterministic "grounded" backend |
| QLoRA script + JSONL dataset | Partial | script and 8-example dataset exist, but no trained adapter/GGUF artifact |
| Guardrails | Partial | input validation present; output/PII/retrieved-content guardrails missing |
| Tests | Working | 39 passed: api 13, orchestrator 4, audio 12, llm 5, vector 4, finetuning 1 |
| CI/CD | Partial | 5-service matrix + Docker build; missing finetuning, mlflow, coverage threshold |
| README | Stale | still describes services as scaffolded/placeholder |

---

## 3. Guiding decisions (professor's architecture vs. PDF)

### Adopt from the professor's architecture (high value, low risk)

- **Dense embeddings** for RAG instead of feature hashing.
- **Parent Document Retrieval** (child chunks for search, parent text for context).
- **Cross-encoder reranking**, then **top-3** selection.
- **QLoRA fine-tuning + MLflow** as the LLM lifecycle story.
- **Guardrails**: prompt-injection, PII, output validation.
- **Evaluation**: retrieval Recall@k, answer faithfulness, latency/cost.
- **Inference optimization**: quantized GGUF serving through Ollama.

### Keep from the existing/PDF design (justified deviations)

- **Qdrant instead of FAISS.** The PDF explicitly names Qdrant/ChromaDB, and Qdrant is already integrated. Document this as a deliberate choice in `LEARNING.md`.
- **Docker Compose instead of Kubernetes.** The PDF requires Compose; K8s is a professor-side theme and not needed for the deliverable.
- **GitHub Actions remains CI/CD; optional Airflow handles local training orchestration.** The PDF requires GitHub Actions for CI. A manual-only Airflow Compose profile is available for dataset/training experiments; it is not part of CI or production deployment.
- **Ollama instead of vLLM.** Ollama already runs quantized GGUF and matches the PDF. vLLM is optional if a GPU is available.
- **No LangFlow.** Visual workflow tooling is not needed; the LangGraph code is the deliverable.

### Explicit non-goals (for now)

- Kubernetes deployment.
- Model pruning.
- Production Airflow deployment and automatic model promotion.
- Langfuse/LangSmith hosted integration (optional if an account/key is available; otherwise use MLflow + custom metrics).

---

## 4. Definition of done

The project is "finished" when all of the following are true.

- [ ] `docker compose up --build` starts all 6 services and every `/health` returns 200.
- [ ] An end-to-end request to `POST /analyze_pcg` with a real WAV returns the full JSON contract.
- [ ] `POST /analyze_pcg/stream` streams SSE events.
- [ ] The LLM path is a **real quantized model** (Ollama/GGUF) or a documented, reproducible fine-tuning artifact, not only a template.
- [ ] `mlflow-server` shows the 5-model benchmark run and the selected ONNX artifact.
- [ ] The selected model is registered in the MLflow Model Registry.
- [ ] RAG uses dense embeddings + reranking and returns top-3 with a measured retrieval score.
- [ ] The 5-model comparison is reported (Recall, Precision, F1, AUC) in the README/report.
- [ ] Pytest passes in all services and CI enforces a coverage floor.
- [ ] README matches reality and documents architecture, commands, ports, and results.
- [ ] `LEARNING.md` contains dated trade-off notes for the design choices.
- [ ] No dataset, venv, `mlruns`, or secret is committed; `cardio_model.onnx` and meta are committed.

---

## 5. Phase 0 — Submission hygiene (P0, 2-3 h)

Goal: make the repository truthful, reproducible, and safe to grade.

### Steps

1. **Refresh `README.md`.**
   - Replace "scaffolded/placeholder" text with the real status table.
   - Add: architecture diagram, ports, how to run, how to test, benchmark results, RAG description.
   - Add a short "current limitations" section (LLM backend, embedding backend).
2. **Run the full verification suite from a clean state.**
   ```powershell
   docker compose config --quiet
   docker compose up --build -d
   docker compose ps
   # for each service:
   Invoke-RestMethod http://localhost:8000/health
   Invoke-RestMethod http://localhost:8001/health
   Invoke-RestMethod http://localhost:8002/health
   Invoke-RestMethod http://localhost:5000/health
   Invoke-RestMethod http://localhost:6333/health
   Invoke-RestMethod http://localhost:11434/health
   ```
3. **Run `mlflow-server/tests/smoke_test.py`** against the live container and keep the real output.
4. **Run the test suite + Ruff in every service** and record real pass counts/coverage.
5. **Confirm `.gitignore` hygiene:** `data/`, `.venv/`, `mlruns/`, `.env` are ignored; ONNX + meta are tracked.
6. **Commit the deliverable state** (only when the team is ready; do not commit datasets).

### Acceptance
- All 6 health checks pass.
- `mlflow-server` smoke test passes.
- All tests pass.
- README no longer claims the services are scaffolds.

---

## 6. Phase 1 — Real LLM fine-tuning and serving (P0)

Goal: satisfy the PDF's "QLoRA 4-bit + MLflow + GGUF in llm-server" requirement with a real artifact.

### 1.1 Choose an execution path

| Option | When | Effort |
|---|---|---|
| A. Full QLoRA on Qwen2.5-7B / Llama-3.1-8B on a GPU (local or Colab) | GPU available | 3-6 h + training time |
| B. QLoRA on a smaller model (Qwen2.5-0.5B/1.5B) as a reproducible proof, plus the 7B config | no GPU | 2-3 h |
| C. Document the pipeline and ship the GGUF base model through Ollama | no GPU, deadline tomorrow | 1-2 h |

Recommended for the deadline: **C for serving + B as evidence**, unless a GPU is available (then A).

### 1.2 Fine-tuning steps

1. Expand `llm_finetuning/data/cardio_instructions.jsonl` from 8 to 100-300 curated examples (ESC/AHA-ACC auscultation, murmur differentials, urgency, next steps).
2. Pin all versions in `llm_finetuning/requirements.txt` (replace `>=` with `==`).
3. Run QLoRA:
   ```powershell
   cd llm_finetuning
   python train_qlora.py --dataset data/cardio_instructions.jsonl --base-model Qwen/Qwen2.5-7B-Instruct
   ```
4. Log to MLflow:
   - params: base model, LoRA r/alpha/dropout, epochs, samples
   - metrics per step: train loss, learning rate, epoch
   - artifacts: adapter, tokenizer config, training config
5. Merge the adapter into the base model, convert to GGUF (e.g. `llama.cpp` convert + `q4_K_M`), and create an Ollama model:
   ```powershell
   ollama create cardioagent-7b -f llm-server/Modelfile
   ollama run cardioagent-7b "Summarize a systolic murmur finding."
   ```
6. Switch serving:
   - `LLM_BACKEND=ollama`
   - `OLLAMA_BASE_URL=http://host.docker.internal:11434` or add an `ollama` service to Compose.
   - Keep `grounded` as the offline/CI fallback.

### 1.3 MLflow Model Registry and inference tracking

1. In the training script, register the ONNX classifier:
   ```python
   mlflow.onnx.log_model(onnx_model, "model")
   mlflow.register_model(f"runs:/{run_id}/model", "cardio_pcg_classifier")
   ```
   (Or use `mlflow.log_artifact` + `MlflowClient.create_model_version`.)
2. In `audio_engine` and `agent-orchestrator`, log inference telemetry to MLflow:
   - label, probability, threshold, n_windows, RMS, clipping
   - per-service latency and total latency
   - model name/version/SHA-256
3. Never log raw audio or filenames; log hashes only.

### Acceptance
- A real LLM artifact exists (adapter/GGUF) and is served, or Option C is explicitly documented as the current serving mode.
- MLflow shows the QLoRA run with loss curves.
- `cardio_pcg_classifier` appears in the Model Registry.
- Inference metrics appear in MLflow.

---

## 7. Phase 2 — Advanced RAG (P0/P1)

Goal: move from lexical hashing to the professor's "Advanced RAG" while keeping Qdrant.

### Steps

1. **Dense embeddings.** (done)
   - Added `fastembed==0.9.1` to `vector-db/requirements.txt` (ONNX, no PyTorch).
   - Compose defaults: `EMBEDDING_BACKEND=fastembed`, model `BAAI/bge-small-en-v1.5` (384-d).
   - `FeatureHashEmbedder` remains the offline fallback for CI; optional `sentence-transformers` path retained.
2. **Parent Document Retrieval.** (done)
   - Each PDF page is a parent; overlapping child chunks carry `parent_id` / `parent_content`.
   - Qdrant payload stores parent context; search collapses children by parent before reranking.
3. **Cross-encoder reranking.** (done)
   - FastEmbed `TextCrossEncoder` with `Xenova/ms-marco-MiniLM-L-6-v2`.
   - Pipeline: dense top-20 -> collapse to parents -> rerank -> top-3.
   - Config switch `RERANK_ENABLED` plus an offline no-op fallback.
4. **Top-3 selection.** (done)
   - `RAG_LIMIT=3`; reranker controls the final order.
5. **RAG evaluation.** (done, extend as needed)
   - Added `vector-db/tests/eval_questions.json` (12 question/expected-doc pairs) and `vector-db/eval_rag.py`.
   - Measured: seed/hash Recall@3 = 1.000, MRR = 1.000; FastEmbed + PDFs + rerank Recall@3 = 1.000, MRR = 1.000, mean top-1 = 0.897.
   - Remaining: answer-faithfulness checks in `agent-orchestrator`.

### Acceptance (met)
- [x] Dense embeddings are the default in Docker Compose.
- [x] Parent retrieval and reranking are implemented and configurable.
- [x] An offline evaluation reports Recall@3 and MRR.
- [x] Tests still pass offline (vector-db: 9 passed).

---

## 8. Phase 3 — Reproducible data engineering (P1, 4-6 h)

Goal: make the "fusion PASCAL + PhysioNet, cleaning, rebalancing" milestone reproducible.

### Steps

1. Add `scripts/data/build_dataset.py`:
   - Accept PASCAL and PhysioNet root directories.
   - Harmonize labels (`normal` vs `abnormal/pathological`).
   - Deduplicate by SHA-256.
   - Resample metadata to 2000 Hz, enforce 2 s/5 s windows.
   - Emit a manifest JSON (path, label, source dataset, patient id, duration, sample rate, hash).
2. Add `scripts/data/rebalance.py`:
   - Class weights (already used), plus optional over-sampling of pathological recordings or augmentation (time shift, gain, noise).
   - Report before/after class counts.
3. Add a **patient-wise split** (train/val/test) to avoid leakage; never split windows randomly across the same recording.
4. Update `01_eda_data_wrangling.ipynb` to call the new scripts and show:
   - source dataset mix
   - class balance before/after
   - sample rate/duration distributions
   - cleaning decisions
   - waveform + Mel examples
5. Keep the dataset out of git; commit only the scripts, manifest schema, and summary statistics.

### Acceptance (met)
- [x] Running the script on one or more source datasets produces a deterministic manifest and class balance.
- [x] The notebook documents the fusion, cleaning, deduplication, label conflicts, and rebalancing.
- [x] Train/val/test splits are recording/patient disjoint (current manifest: 0 groups across splits).
- [x] `train_benchmark.py --manifest` consumes the manifest splits.
- [x] Offline tests: 8 passed in `scripts/data/tests`; 3 new manifest-training tests in `audio_engine`.

---

## 9. Phase 4 — Security and guardrails (P1, 3-4 h)

Goal: complete the PDF's "Guardrails & Industrialisation" requirement.

### Steps

1. **Output guardrails.** Validate the LLM response against `ClinicalAssessment` (already done), and add:
   - forbidden definitive-diagnosis phrases ("you have", "diagnosis is")
   - maximum length
   - required evidence citation when `clinical_evidence` is non-empty
2. **PII protection.** Add regex/redaction for email, phone, and obvious identifiers in prompts and logs; keep logging hashes only.
3. **Retrieved content is untrusted.** Wrap retrieved text in a delimited data block in the prompt, and scan it for injection patterns before use.
4. **Prompt-injection coverage.** Keep the existing gateway patterns; add tests for encoded/whitespace variants.
5. **Auth/rate limiting.** Keep the API key and in-memory limiter; document that a shared store (Redis) is required for multi-replica production.

### Acceptance (met)
- [x] New guardrail tests exist for output refusal, PII redaction, and injected retrieved text.
- [x] No raw PII or audio appears in logs (verified live for an email-bearing prompt).
- [x] All tests pass offline: api-gateway 16, agent-orchestrator 11, full suite 69.
- [x] Citations are validated against retrieved evidence and required when evidence exists.

---

## 10. Phase 5 — CI/CD/CT completeness (P1, 2-3 h)

Goal: make the pipeline match the PDF's "test + coverage + build".

### Steps

1. Add `llm_finetuning` and `mlflow-server` to the GitHub Actions matrix (or add dedicated jobs).
2. Add a coverage floor:
   ```yaml
   pytest -v --cov=app --cov-report=term-missing --cov-fail-under=80
   ```
   Adjust per service after measuring the real baseline.
3. Add an end-to-end job:
   - `docker compose up --build -d`
   - wait for all health checks
   - run `mlflow-server/tests/smoke_test.py`
   - run one `POST /analyze_pcg` with `api-gateway/wav_samples/file_example_WAV_1MG.wav`
   - `docker compose down -v`
4. Add image build caching and (optionally) push to GHCR.
5. Align Python versions: either standardize on 3.11 everywhere or document 3.13 for audio/vector. Update `CLAUDE.md` to match the Dockerfiles.

### Acceptance (met)
- [x] CI runs lint + tests + coverage for all runnable services (5-service matrix + llm_finetuning + data scripts).
- [x] CI builds and smoke-tests the stack (GHA layer cache, health waits, MLflow smoke test, `/analyze_pcg`).
- [x] Coverage floors fail the build when regressed (85/85/85/85/80/40/70).
- [x] `mlflow-server` is exercised by the docker-e2e smoke test.
- [x] Python 3.11/3.13 split is documented in README and CLAUDE.md.

---

## 11. Phase 6 — Observability and evaluation (P2)

Goal: cover the professor's evaluation/observability theme without overscoping.

### Steps

1. Log inference metrics to MLflow (Phase 1.3).
2. Add a benchmark report table:
   - per-model Recall/Precision/F1/AUC
   - inference latency
   - memory/VRAM usage
3. Optional: Langfuse/LangSmith if an account is available; otherwise document that MLflow + structured logs cover tracing.
4. Add a small "clinical safety" evaluation set: normal vs pathological summaries, urgency correctness, action completeness.

### Acceptance
- A reproducible evaluation script and a results table exist.
- Latency and memory numbers are recorded in the report.

---

## 12. Phase 7 — Report and deliverables (P0, 3-4 h)

### Steps

1. Update `README.md` with:
   - architecture diagram and service table
   - run/test commands
   - benchmark results
   - RAG design and evaluation
   - security and privacy rules
   - known limitations and next steps
2. Add `docs/ARCHITECTURE.md` (or a section in README) covering:
   - request lifecycle
   - data flow
   - contracts
   - deployment topology
3. Add benchmark plots (confusion matrices, Recall/F1 bar chart, loss curve).
4. Add coverage report (`coverage.xml` or a table) and memory/VRAM numbers.
5. Add dated trade-off bullets to `audio_engine/docs/LEARNING.md` for:
   - Qdrant vs FAISS
   - 2000 Hz / 2 s window choice
   - hash embedder fallback vs dense embeddings
   - Ollama/GGUF vs vLLM
   - simulated vs trained LLM backend
6. Verify deliverable file names against the PDF. If the grader expects `rag_engine/`, `agents/`, `docker/`, `api/`, add thin README/index files or symlinks that point to the actual folders, and document the mapping.

### Acceptance
- A grader can read the README and reproduce the demo.
- Every PDF deliverable is either present or explicitly mapped/documented.

---

## 13. 48-hour execution schedule (deadline-critical)

### Day 0 (today)

| Time | Work | Output |
|---|---|---|
| Morning | Phase 0: README, full test run, compose up, health checks, smoke test | verified baseline |
| Midday | Phase 7: report skeleton, architecture diagram, results tables | report draft |
| Afternoon | Phase 1: LLM serving path (Option C/B) + MLflow registry/inference logging | credible LLM story |
| Evening | Phase 2: dense embeddings + reranker + top-3 + eval set | Advanced RAG |
| Night | Phase 5: CI matrix + coverage floor; fix failures | green CI |

### Day 1 (submission day)

| Time | Work | Output |
|---|---|---|
| Morning | Phase 4: output/PII guardrails + tests | security complete |
| Midday | Final end-to-end demo, screenshots, coverage | demo package |
| Afternoon | README/report polish, freeze deliverables | submission |

### If only 6 hours remain

Do in this order: README refresh -> `docker compose up` + health -> MLflow smoke -> MLflow registry/inference logging -> dense embedder (fallback safe) -> report results table. Skip parent retrieval, reranking, data scripts, and extra CI jobs.

---

## 14. Risks and mitigations

| Risk | Mitigation |
|---|---|
| No GPU for 7B QLoRA | Use a small-model proof + ship quantized base GGUF via Ollama; document the 7B command |
| Model downloads break offline tests | Keep hash embedder / grounded backend as fallbacks; mock in tests |
| `data/` is gitignored, so RAG corpus is missing on clone | Commit a small curated guideline JSON, or document the data download step |
| Dense embeddings change retrieval scores and break thresholds | Default `RAG_SCORE_THRESHOLD=0.0`, evaluate, then tune |
| CI build is slow | Cache pip and Docker layers; keep the e2e job optional on PRs |
| Deliverable folder names differ from PDF | Add mapping docs or thin wrapper folders |
| Stale README misleads grader | Phase 0 fixes this first |

---

## 15. Command cookbook

```powershell
# Tests (repeat per service)
cd api-gateway; .\.venv\Scripts\python.exe -m pytest -q
cd agent-orchestrator; .\.venv\Scripts\python.exe -m pytest -q
cd audio_engine; .\.venv\Scripts\python.exe -m pytest -q
cd llm-server; .\.venv\Scripts\python.exe -m pytest -q
cd vector-db; .\.venv\Scripts\python.exe -m pytest -q

# Stack
docker compose config --quiet
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://localhost:5000/health
Invoke-RestMethod http://localhost:8002/health
Invoke-RestMethod http://localhost:8000/health

# MLflow smoke test
cd mlflow-server
python tests/smoke_test.py

# End-to-end request
curl.exe -X POST http://localhost:8000/analyze_pcg `
  -F "file=@api-gateway/wav_samples/file_example_WAV_1MG.wav" `
  -F "prompt=Patient reports exertional dyspnea"
```

---

## 16. Deliverable checklist (mapped to the PDF)

- [x] `01_eda_data_wrangling.ipynb` — fusion, cleaning, rebalancing, visualizations
- [x] `audio_engine/` — 5 algorithms, MLflow, `cardio_model.onnx`
- [x] `llm_finetuning/` — 108-record JSONL dataset, QLoRA script, MLflow loss/artifacts (GGUF export optional post-training)
- [x] Automated tests — audio, API, agents, data scripts, coverage floors
- [x] `.github/workflows/mlops-ci-cd.yml` — tests + coverage + Docker e2e build
- [x] RAG module — chunking, FastEmbed dense embeddings, parent retrieval, reranking, Qdrant
- [x] Multi-agent module — LangGraph graph, prompts, Pydantic schemas, guardrails
- [x] Docker architecture — 6 Dockerfiles + working Compose (+ optional `ollama` profile)
- [x] API gateway — FastAPI `/analyze_pcg` + `/analyze_pcg/stream` + dashboard
- [ ] Technical report — benchmark plots, coverage/latency/memory/VRAM table (Phase 6)

---

## 17. Notes on the professor's architecture document

Adopt where it adds value: dense embeddings, parent-document retrieval, cross-encoder reranking, top-3, QLoRA, MLflow, guardrails, evaluation.

Do not force: FAISS (Qdrant is already required by the PDF), LangFlow, Jenkins, Airflow, Kubernetes, pruning, vLLM (unless GPU). Document each deviation and the reason in `LEARNING.md`.

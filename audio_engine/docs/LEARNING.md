# Audio Engine Design Decisions & Engineering Log

## 2026-12-03 — Visible, Model-Level Airflow Benchmark Stages
- **Shared features with a separate test cache:** extracting train/validation features once avoids repeating expensive preprocessing five times; held-out test arrays are opened only by final evaluation. This reduces leakage risk, at the cost of disk space and per-task cache reloads.
- **Five explicitly named and chained training tasks:** only one model task is queued at a time, avoiding Celery queued-task expiry while the single worker is busy. This controls CPU and memory pressure but keeps model training sequential even if worker concurrency is later raised.
- **Validation chooses; held-out test does not:** all candidates are compared with recording-level validation metrics, then only the selected candidate is evaluated once on test data, preserving the existing separation.
- **Short MLflow runs linked by a run hash:** each model task and final evaluation has its own completed MLflow run tagged with the same opaque workflow hash, avoiding a parent run left open across multiple Airflow task lifetimes.
- **Candidate remains staged:** the final ONNX and aggregate reports are validated in a run-specific directory; the serving model is never overwritten or automatically promoted.

## 2026-12-03 — Kubernetes Request Deadline
- **Shared 60-second deadline:** local LLM inference took about 26 seconds in a measured request, leaving too little room under the original 30-second timeout for normal variation.
- **Bounded rather than unlimited wait:** gateway and orchestrator deadlines stay aligned and finite, avoiding an unbounded clinical request while allowing slower local inference.
- **Latency is still an operational concern:** increasing the deadline prevents premature gateway failures but does not reduce inference time; sustained near-limit requests call for investigation of local CPU and model-serving capacity.

## 2026-12-03 — Kubernetes & LangSmith Deployment Trade-offs
- **Single-node Kubernetes baseline:** Docker Desktop and local `:dev` images make the six-service topology reproducible for development, but are not a production release or availability strategy.
- **Internal-only service exposure:** ClusterIP services plus a local port-forward limit network exposure; public ingress remains a separate security decision requiring authentication and TLS.
- **One replica for stateful and rate-limited components:** SQLite-backed MLflow, embedded Qdrant, and the in-memory gateway rate limiter constrain horizontal scaling until shared backends are introduced.
- **Manual LangSmith summaries instead of automatic graph tracing:** this sacrifices per-node prompt/output debugging but prevents clinical payloads, audio, and retrieved evidence from being sent to a third party.
- **LangSmith disabled by default:** operators must supply a secret and explicitly enable telemetry after reviewing organizational retention and data-handling requirements.

## 2026-12-03 — Optional Airflow Training Orchestration
- **Airflow as an opt-in Compose profile:** the scheduler, API server, DAG processor, triggerer, worker, Postgres metadata database, and Redis broker stay out of the default six-service startup. This adds local workflow automation without changing the clinical request path or CI stack.
- **Dedicated training virtual environment in the worker:** Airflow's Python dependencies remain separate from the audio-engine training pins, avoiding dependency resolution conflicts while matching the existing Python 3.13 training runtime.
- **Manual runs and staged candidates:** the DAG is trigger-only and validates its benchmark outputs in an isolated run directory. It does not auto-promote a candidate over the serving ONNX model, avoiding an unreviewed deployment based on a single benchmark.
- **Aggregate-only Airflow task outputs:** worker subprocess output is captured, and only allowlisted aggregate progress and evaluation events reach task logs. XCom carries manifest/candidate paths only; raw stderr and recording-level metadata remain hidden.
- **Privacy-safe failure diagnostics:** failed subprocesses expose only the exception class and stage in Airflow logs, not traceback paths or record-specific details.
- **Local Compose scope:** Postgres and Redis provide persistent Airflow metadata and Celery task dispatch, but the official Compose-based setup is not production-hardened; production authentication, secrets, artifact storage, availability, and deployment controls remain future work.

## 2026-12-03 — Recording-Level Model Evaluation
- **One score per recording:** window probabilities are averaged before evaluation, matching the serving aggregation behavior and avoiding treating correlated windows as independent examples. This reduces the effective sample count but makes the reported unit clearer.
- **Validation and test have separate jobs:** recordings are split before windowing; model selection and threshold trade-offs use validation only, while the held-out test is evaluated once for the validation-selected model.
- **Recall-first selection remains a trade-off:** the configured threshold is reported alongside precision, recall, F1, specificity, and threshold curves. This preserves current screening-oriented selection without presenting it as a clinically approved operating point.
- **Aggregate report artifacts:** JSON, Markdown, HTML, and chart files explain model comparison, threshold behavior, loss curves, and held-out confusion counts without embedding recording paths, names, or identifiers.

## 2026-12-03 — Signal-First Dashboard & Report Access
- **Waveform preview is local to the browser:** decoding the selected WAV for its visible waveform avoids adding a signal-preview endpoint or storing another audio copy; it is an orientation aid, not a clinical visualization.
- **Reports use a read-only candidate mount:** the gateway returns aggregate metrics and an allowlist of generated PNG charts, not candidate models, manifests, or arbitrary files. This adds a narrow API surface while keeping the training artifacts out of static hosting.
- **No fabricated performance state:** the report view stays explicit when no completed report exists. This means the model comparison remains empty until a benchmark finishes, rather than borrowing validation numbers from an unrelated run.
- **Architecture map is explanatory, not live topology:** service relationships and ports come from the deployment design; only the gateway status is queried live, so the diagram does not imply health checks that the backend does not provide.

## 2026-12-03 — CPU-only Training Dependencies
- **CPU-specific PyTorch wheels:** the Airflow worker and local training flow do not require a GPU, so the training requirements pin CPU wheels and avoid installing CUDA libraries.
- **Separate package index:** the CPU wheel index is an extra index, leaving PyPI available for the other pinned training dependencies.
- **Runtime isolation:** these training-only pins do not change the audio-engine inference requirements or default service image.

## 2026-12-02 — Architecture, RAG Store, & LLM Serving Trade-offs
- **Qdrant vs. FAISS:** Qdrant is required/supported by the project specification and runs as a dedicated HTTP microservice with persistent storage (`qdrant_data`), payload filtering, and clean separation from `agent-orchestrator`. FAISS would require embedding the index inside an application process and building a custom persistence layer.
- **Ollama / GGUF vs. vLLM:** Ollama runs quantized GGUF models on CPU or consumer GPUs (6–8 GB VRAM) with zero extra serving boilerplate and matches the specification; vLLM targets datacenter GPUs with high-throughput PagedAttention and is unnecessary for local single-clinician demos.
- **Grounded Local Fallback vs. Trained QLoRA LLM:** `llm-server` defaults to `LLM_BACKEND=grounded` so `docker compose up` and CI/CD pass deterministically on any machine without a 4–8 GB model download. `llm_finetuning/train_qlora.py` provides the 4-bit NF4 QLoRA adaptation path (`Qwen/Qwen2.5-1.5B-Instruct` for 6 GB VRAM, `Qwen/Qwen2.5-7B-Instruct` for larger GPUs), and an optional `ollama` Compose profile enables switching via `LLM_BACKEND=ollama`.

## 2026-12-02 — CI/CD/CT Trade-offs
- **Per-Service Coverage Floors:** floors are calibrated to the measured baseline (85% for gateway/orchestrator/audio/LLM, 80% for vector-db, 40% for fine-tuning, 70% for data scripts) rather than a single 80% target. The fine-tuning floor is lower because the QLoRA training path requires a GPU and heavy dependencies that CI intentionally does not execute.
- **GitHub Actions Layer Cache:** each service build uses `type=gha` with a per-service scope, so the vector-db (FastEmbed) and MLflow images benefit from cached layers on later runs; the first run is slower.
- **End-to-End in the Same Compose Stack:** the e2e job builds the real images, starts the real network, waits for every health check, runs the MLflow smoke test inside the MLflow container, and calls `/analyze_pcg`. This avoids a separate mock stack and catches wiring regressions.
- **Python 3.11/3.13 Split:** API, orchestrator, LLM, and MLflow use 3.11; audio_engine and vector-db use 3.13 for their pinned ONNX/torch wheels. CI mirrors the Dockerfiles instead of forcing one interpreter everywhere.
- **CI Data Is Synthetic/Small:** unit tests use generated waveforms and a tiny manifest; the real dataset stays out of git and is only used for local training/reporting.

## 2026-12-02 — Security Guardrail Trade-offs
- **Reject Obvious PII at the Gateway:** emails, phone numbers, dates of birth, and long identifiers are rejected before any downstream call, so raw PII never reaches the orchestrator or LLM. `redact_pii()` remains available for any future log field that must include free text.
- **Untrusted Retrieved Content:** guideline excerpts are scanned for injection patterns, suspicious hits are dropped, and accepted text is HTML-escaped and wrapped in `<retrieved_evidence>` tags. This prevents a compromised PDF from turning into instructions.
- **Safe Fallback Instead of Hard Failure:** when the LLM produces a definitive-diagnosis phrase, the orchestrator withholds it and returns a safe review-oriented assessment instead of failing the whole clinical request.
- **Citation Enforcement:** the orchestrator attaches retrieved evidence IDs, filters out invented citations, and requires at least one citation when evidence exists, making grounding auditable.
- **Rate Limiting Scope:** the current limiter is in-memory and per replica; a shared Redis store is the production upgrade when the gateway scales horizontally.

## 2026-12-02 — Data Engineering & Rebalancing Trade-offs
- **Manifest as Single Source of Truth:** `data/processed/manifest.json` records source, label, patient/recording id, SHA-256, format, duration, and window counts. Training, evaluation, and the notebook all consume the same artifact instead of re-discovering files differently.
- **SHA-256 Deduplication:** duplicate recordings are removed by content hash rather than filename, which catches copies with different names and prevents inflated class counts.
- **Label-Conflict Exclusion:** when the same patient/recording id appears with both `normal` and `pathological` labels, the default policy excludes the group. The current corpus contains one such conflict (`201106141148`), so 2 files are removed instead of training on contradictory labels.
- **Grouped Splits:** windows from one recording are never split across train/val/test. When patient IDs are unavailable, the recording id is used as the grouping key; an optional metadata CSV or `--group-regex` upgrades this to true patient-level grouping.
- **Rebalancing Strategy:** class weights are the default because they preserve all data; oversampling and deterministic shift/gain/noise augmentation are available when a larger effective minority class is needed. Augmented copies stay in their source split to avoid leakage.

## 2026-12-02 — Advanced RAG & Vector Store Trade-offs
- **FastEmbed (ONNX) vs. Sentence-Transformers (PyTorch):** FastEmbed provides dense embeddings and cross-encoder reranking without a ~2 GB PyTorch dependency, keeping the `vector-db` image small and the Docker build reproducible on CPU-only machines.
- **Page-Level Parent Document Retrieval:** each PDF page is stored as a parent and split into overlapping child chunks; embedding children improves match precision, while returning the parent page gives the LLM enough surrounding context for clinical reasoning.
- **Cross-Encoder Before Top-3:** vector search over child chunks is cheap but noisy; reranking the candidate parents with `Xenova/ms-marco-MiniLM-L-6-v2` then selecting the top 3 improves precision without flooding the LLM prompt.
- **Query Expansion for a Binary Classifier:** the acoustic model only predicts normal/pathological, so the orchestrator expands the pathological query with common valvular terms. Without this, the normal-S1/S2 guideline (which contains the phrase "without pathological murmurs") could outrank the relevant pathological guideline.
- **Offline Hash Fallback:** CI and unit tests use the deterministic feature-hash embedder and disable reranking, so the RAG tests stay offline and fast while production uses the dense path.

## 2026-12-01 — Signal Processing & Feature Pipeline Trade-offs
- **2000 Hz Target Sample Rate:** Heart sounds (S1, S2, and murmurs) carry nearly all diagnostic energy below 1000 Hz. Resampling all recordings to 2000 Hz (Nyquist = 1000 Hz) via deterministic polyphase filtering (`scipy.signal.resample_poly`) harmonizes heterogeneous PASCAL/PhysioNet sample rates while keeping spectrogram tensors compact.
- **2.0s Sliding Windows with 1.0s Hop:** A 2.0s window captures at least 1–3 complete cardiac cycles at typical resting heart rates (60–100 BPM) without diluting transient murmurs across long recordings, and a 50% overlap (1.0s hop) avoids boundary-splitting artifacts without zero-padding.
- **Pre-normalization Signal Quality Gate:** RMS energy and clipping ratio are evaluated *before* DC removal and peak normalization so silent or saturated recordings are reliably caught and rejected with `422 SIGNAL_DEGRADED` rather than being artificially amplified.
- **Dual Feature Representation (1D + 2D):** Extracting both 1D summary statistics (MFCC, delta-MFCC, ZCR, RMS) and standardized log-Mel spectrograms `(1, n_mels, n_frames)` from the exact same `app/features.py` module allows fair benchmarking across tabular (Decision Tree, SVM) and deep learning (CNN, ResNet, Transformer-CNN) models with zero train/serve skew.

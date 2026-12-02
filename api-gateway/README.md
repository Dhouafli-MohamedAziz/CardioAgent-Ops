# API Gateway Microservice (`api-gateway`)

The **API Gateway** is the sole public-facing HTTP entry point for the **CardioAgent-Ops** platform. Built with **FastAPI**, **Pydantic v2**, and **HTTPX**, it acts as the security, validation, and routing boundary between external clients (clinicians / frontends) and the internal `docker-network` microservices.

---

## 1. Service Identity & Configuration

| Property | Value | Source |
| :--- | :--- | :--- |
| **Service Name** | `api-gateway` | `app/config.py` / `.env.example` |
| **Directory** | `api-gateway/` | Repository root |
| **Exposed Port** | `8000` (`API_GATEWAY_PORT=8000`) | `Dockerfile` / `.env.example` |
| **Downstream Target** | `http://agent-orchestrator:8001` (`ORCHESTRATOR_URL`) | `app/config.py` / `docs/CONTRACTS.md` |
| **Framework** | FastAPI `0.142.3`, Uvicorn `0.54.0`, Pydantic `2.13.5`, HTTPX `0.29.0` | `requirements.txt` |

---

## 2. Implemented Architecture & Modules

```text
api-gateway/
├── app/
│   ├── __init__.py
│   ├── config.py        # Environment-driven Settings + cached get_settings()
│   ├── errors.py        # Standard {"error": {"code", "message"}} models & FastAPI handlers
│   ├── schemas.py       # Pydantic v2 contracts (HealthResponse, OrchestrateResponse, etc.)
│   ├── guardrails.py    # WAV PCM validation, prompt/UUID/SHA-256 checks, RateLimiter, API key auth
│   ├── client.py        # Async OrchestratorClient (POST /api/v1/orchestrate + SSE streaming)
│   └── main.py          # FastAPI app factory (create_app), lifespan, /health, /analyze_pcg, /analyze_pcg/stream
├── tests/
│   └── test_api_gateway.py  # 16 offline async unit & integration tests (synthetic WAV + MockTransport)
├── Dockerfile           # Multi-stage python:3.11-slim build, non-root appuser, HEALTHCHECK
├── .dockerignore
├── requirements.txt     # Pinned runtime dependencies
└── requirements-dev.txt # Pinned test & lint dependencies (pytest, pytest-cov, ruff)
```

---

## 3. Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Clinician dashboard (static HTML/CSS/JS). |
| `GET` | `/health` | Liveness probe returning `{"status": "ok", "service": "api-gateway", "version": "0.2.0"}`. |
| `POST` | `/analyze_pcg` | Validates `file` (16-bit PCM WAV), optional `session_id` (UUIDv4), `anonymized_patient_hash` (SHA-256), `prompt`, and `X-API-Key`, then delegates to `agent-orchestrator` (`POST /api/v1/orchestrate`) and returns `OrchestrateResponse`. |
| `POST` | `/analyze_pcg/stream` | Applies the same guardrails and proxies `text/event-stream` (SSE) tokens from `agent-orchestrator` back to the client. |

---

## 4. What Was Built (Step-by-Step)

1. **Step 1 — Configuration & Dependency Pinning (`app/config.py`, `requirements.txt`, `requirements-dev.txt`)**
   - Added `Settings` in `app/config.py` loading all runtime parameters from environment variables (`ORCHESTRATOR_URL`, `REQUEST_TIMEOUT_S`, `MAX_FILE_SIZE_BYTES`, `MIN_AUDIO_DURATION_S`, `MAX_PROMPT_LENGTH`, `RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_S`, `API_KEY`, `ENABLE_STREAMING`).
   - Cleaned up `requirements.txt` to pin runtime packages (`fastapi==0.142.3`, `httpx==0.29.0`, `pydantic==2.13.5`, `python-multipart==0.0.32`, `uvicorn==0.54.0`) and separated dev tools into `requirements-dev.txt` (`pytest==9.2.0`, `pytest-cov==7.1.0`, `ruff==0.17.6`).

2. **Step 2 — Standardized Error Envelope (`app/errors.py`)**
   - Implemented `ErrorDetail`, `ErrorResponse`, and `GatewayError` matching `docs/CONTRACTS.md` (`{"error": {"code": "...", "message": "..."}}`).
   - Registered FastAPI exception handlers for `GatewayError`, `RequestValidationError` (`422 VALIDATION_ERROR`), `HTTPException` (`401 UNAUTHORIZED`, `429 RATE_LIMIT_EXCEEDED`, `400 BAD_REQUEST`), and uncaught `Exception` (`500 INTERNAL_SERVER_ERROR` without leaking stack traces).

3. **Step 3 — Contract Schemas (`app/schemas.py`)**
   - Defined strict Pydantic v2 models: `HealthResponse`, `SignalQuality`, `ModelInfo`, `AudioAnalysis`, `ClinicalEvidence`, `ClinicalAssessment`, `Telemetry`, and `OrchestrateResponse`.

4. **Step 4 — Input Guardrails, Auth & Rate Limiting (`app/guardrails.py`)**
   - Implemented `validate_wav_bytes` using Python's `wave` module: rejects empty payloads (`400 EMPTY_FILE`), oversized files (`422 VALIDATION_ERROR`), non-`RIFF`/`WAVE` or non-16-bit PCM files (`400 INVALID_AUDIO_FORMAT`), and recordings shorter than `MIN_AUDIO_DURATION_S` (`400 AUDIO_TOO_SHORT`).
   - Added `validate_session_id` (UUIDv4), `validate_patient_hash` (64-hex SHA-256), `validate_prompt` (length, control chars, PII rejection, URL-decoded/whitespace-normalized prompt-injection patterns), `redact_pii` for log safety, `verify_api_key` (`X-API-Key`), and sliding-window `RateLimiter` (`429 RATE_LIMIT_EXCEEDED`).
   - PII guardrails reject emails, phone numbers, dates of birth, and 9+ digit identifiers before any downstream call; PII is never echoed in errors or logs.

5. **Step 5 — Async Orchestrator Client & Privacy Protection (`app/client.py`)**
   - Built `OrchestratorClient` using `httpx.AsyncClient` for `POST /api/v1/orchestrate` and SSE streaming.
   - Replaced raw uploaded filenames with a generic `"pcg_recording.wav"` in downstream multipart payloads so patient-identifying filenames never leave the gateway.
   - Propagated downstream `{"error": ...}` responses and mapped network/timeout failures to `502 SERVICE_UNAVAILABLE` and `504 SERVICE_TIMEOUT`.

6. **Step 6 — FastAPI Application & Containerization (`app/main.py`, `Dockerfile`, `.dockerignore`)**
   - Built `create_app()` with FastAPI `lifespan` managing `RateLimiter` and `OrchestratorClient`, logging only the audio SHA-256 digest and numeric metadata.
   - Added a multi-stage `python:3.11-slim` `Dockerfile` running as non-root `appuser` on port `8000` with a built-in `HEALTHCHECK`.

7. **Step 7 — Offline Test Suite & Linting (`tests/test_api_gateway.py`)**
   - Wrote 16 offline tests using synthetic `wave`/`struct` PCM waveforms and `httpx.MockTransport` covering `/health`, the dashboard, full orchestration, privacy logging, all WAV/metadata/prompt guardrails, PII rejection/redaction, injection variants, API key auth, rate limiting, downstream errors/timeouts, and SSE streaming.
   - Verified with `pytest -q` (**16 passed**) and `ruff check app tests` (**All checks passed**).

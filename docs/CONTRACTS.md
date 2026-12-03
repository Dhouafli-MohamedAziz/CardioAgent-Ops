# CardioAgent-Ops Inter-Service Communication Contracts

This document specifies the exact JSON and HTTP communication contracts between the microservices in the CardioAgent-Ops ecosystem.

---

## Architecture Overview

All inter-service traffic flows over the internal Docker network `docker-network`.

```
[ Client / Clinician ]
         │
         ▼ (HTTP 8000)
┌─────────────────┐
│   api-gateway   │
└────────┬────────┘
         │ (HTTP 8001: POST /api/v1/orchestrate)
         ▼
┌────────────────────────────────────────────────────────┐
│                   agent-orchestrator                   │
└──────┬──────────────────────┬───────────────────┬──────┘
       │                      │                   │
       ▼ (HTTP 8002)          ▼ (HTTP 6333)       ▼ (HTTP 11434)
┌──────────────┐       ┌─────────────┐     ┌──────────────┐
│ audio-engine │       │  vector-db  │     │  llm-server  │
│(POST /predict│       │(POST /search│     │ (POST /chat) │
└──────────────┘       └─────────────┘     └──────────────┘
```

---

## 1. Standard Error Format

All services must return errors conforming to the following root JSON schema:

```json
{
  "error": {
    "code": "INVALID_AUDIO_FORMAT",
    "message": "Supplied file is not a valid RIFF/WAVE 16-bit PCM audio stream."
  }
}
```

### Schema Definition
| Field | Type | Description |
|---|---|---|
| `error.code` | string | Machine-readable, uppercase snake_case error identifier. |
| `error.message` | string | Human-readable explanation of the error. Must not leak sensitive system paths or patient data. |

### Common Error Codes
| HTTP Status | Error Code | Description |
|---|---|---|
| 400 | `EMPTY_FILE` | Audio payload contains 0 bytes. |
| 400 | `INVALID_AUDIO_FORMAT` | Audio does not conform to required RIFF/WAVE specification. |
| 400 | `AUDIO_TOO_SHORT` | Audio duration is shorter than minimum analysis window. |
| 422 | `SIGNAL_DEGRADED` | Audio signal is silent or exhibits excessive clipping. |
| 422 | `VALIDATION_ERROR` | Request payload fails schema or field constraints. |
| 502 | `SERVICE_UNAVAILABLE` | Downstream dependency failed or is unreachable. |
| 504 | `SERVICE_TIMEOUT` | Downstream dependency exceeded allotted SLA deadline. |
| 500 | `INTERNAL_SERVER_ERROR`| Uncaught internal exception. |

---

## 2. API Gateway ➔ Agent Orchestrator

The API Gateway performs initial authentication, rate-limiting, and basic WAV validation, then delegates analysis to the Agent Orchestrator.

### Request
- **Method:** `POST`
- **Path:** `/api/v1/orchestrate`
- **Content-Type:** `multipart/form-data`

#### Form Parameters
| Parameter | Type | Required | Description |
|---|---|---|---|
| `file` | Binary (audio/wav) | Yes | Valid WAV audio recording (PCG phonocardiogram). |
| `session_id` | string (UUIDv4) | No | Optional client tracking correlation ID. |
| `anonymized_patient_hash` | string (SHA-256) | No | De-identified patient/recording hash (no PII). |
| `prompt` | string | No | Known diagnosis or clinical context; PII and prompt injection are rejected. |
| `question` | string | No | Follow-up question about the current recording; re-runs audio/RAG/LLM with the same file and context. |

### Success Response (`200 OK`)
- **Content-Type:** `application/json`

```json
{
  "request_id": "a5c78b2e-7491-4e4f-b6e8-8d5f309a1c12",
  "status": "completed",
  "audio_analysis": {
    "label": "pathological",
    "probability_pathological": 0.875,
    "threshold": 0.50,
    "n_windows": 5,
    "window_probabilities": [0.82, 0.89, 0.85, 0.91, 0.88],
    "duration_s": 10.0,
    "signal_quality": {
      "rms": 0.0452,
      "clipped_ratio": 0.0012,
      "is_silent": false
    },
    "model": {
      "name": "cardio_pcg_classifier",
      "version": "1.0.0",
      "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    }
  },
  "clinical_evidence": [
    {
      "id": "doc-aortic-stenosis-01",
      "score": 0.912,
      "source": "ESC Valvular Heart Disease Guidelines",
      "excerpt": "A harsh crescendo-decrescendo systolic murmur radiating to the carotids is characteristic of aortic stenosis."
    }
  ],
  "clinical_assessment": {
    "answer": "The recording shows a pathological heart-sound pattern; this screening cannot diagnose a specific condition.",
    "summary": "High acoustic probability of pathological heart sound pattern consistent with systolic murmur.",
    "urgency": "moderate",
    "recommended_actions": [
      "Recommend confirmatory transthoracic echocardiogram (TTE).",
      "Correlation with clinical symptoms (angina, syncope, dyspnea)."
    ],
    "citations": ["guideline-valve-004"]
  },
  "telemetry": {
    "audio_engine_latency_ms": 42.5,
    "vector_db_latency_ms": 18.2,
    "llm_server_latency_ms": 320.1,
    "total_latency_ms": 385.0
  }
}
```

---

> **Guardrail fields:** `clinical_assessment.citations` lists the retrieved
> evidence IDs used to ground the assessment. Every citation is validated
> against the retrieved evidence; when evidence is present, at least one is
> required. `clinical_assessment.answer` preserves the direct model response
> shown in follow-up chat. Answers and assessment fields are length-limited;
> definitive diagnoses and unsupported specific-condition inferences are
> withheld and replaced with a safe review message. Retrieved evidence is
> treated as untrusted data and wrapped in `<retrieved_evidence>` tags before
> the LLM prompt.

## 3. Agent Orchestrator ➔ Audio Engine (`POST /predict`)

The Audio Engine executes deterministic signal preprocessing, windowing, feature extraction, and ONNX Runtime model inference.

### Request
- **Method:** `POST`
- **Path:** `/predict`
- **Content-Type:** `multipart/form-data`

#### Form Parameters
| Parameter | Type | Required | Description |
|---|---|---|---|
| `file` | Binary (audio/wav) | Yes | Raw 16-bit PCM WAV stream. |
| `prompt` | string | No | Known diagnosis or clinical context supplied by the clinician. |
| `question` | string | No | Follow-up question; added to both RAG retrieval and the LLM request for a grounded answer. |

### Success Response (`200 OK`)
- **Content-Type:** `application/json`

```json
{
  "label": "pathological",
  "probability_pathological": 0.875,
  "threshold": 0.5,
  "n_windows": 5,
  "window_probabilities": [
    0.82,
    0.89,
    0.85,
    0.91,
    0.88
  ],
  "duration_s": 10.0,
  "signal_quality": {
    "rms": 0.0452,
    "clipped_ratio": 0.0012,
    "is_silent": false
  },
  "model": {
    "name": "cardio_pcg_classifier",
    "version": "1.0.0",
    "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
  }
}
```

#### Field Specifications
| Field | Type | Domain / Range | Description |
|---|---|---|---|
| `label` | string | `"normal"` \| `"pathological"` | Final classification decision based on threshold comparison. |
| `probability_pathological` | float | `[0.0, 1.0]` | Aggregated pathological probability across all windows. |
| `threshold` | float | `[0.0, 1.0]` | Operating decision threshold applied (default `0.5`). |
| `n_windows` | integer | `>= 1` | Total number of fixed-duration sliding analysis windows evaluated. |
| `window_probabilities` | array of floats | each in `[0.0, 1.0]` | Pathological probability computed for each individual window. |
| `duration_s` | float | `> 0.0` | Total audio file duration in seconds. |
| `signal_quality.rms` | float | `>= 0.0` | Root Mean Square energy of the normalized audio signal. |
| `signal_quality.clipped_ratio`| float | `[0.0, 1.0]` | Fraction of samples saturated at maximum amplitude range. |
| `signal_quality.is_silent` | boolean | `true` \| `false` | True if RMS energy is below silence cutoff threshold. |
| `model.name` | string | non-empty string | Name identifier of the ONNX classifier. |
| `model.version` | string | semver string | Exact semantic version of the trained model deliverable. |
| `model.sha256` | string | 64 hex characters | Cryptographic SHA-256 digest of `cardio_model.onnx`. |

### Error Response Example (`422 Unprocessable Entity`)
```json
{
  "error": {
    "code": "SIGNAL_DEGRADED",
    "message": "Signal is silent (RMS energy 0.0001 below minimum threshold 0.005)."
  }
}
```

---

## 4. Agent Orchestrator ➔ Vector DB

The Vector DB service (Qdrant / similarity search) stores vectorized cardiology clinical guidelines, murmur typologies, and differential diagnostic references.

### Request
- **Method:** `POST`
- **Path:** `/api/v1/search` (or `/collections/pcg_guidelines/points/search`)
- **Content-Type:** `application/json`

```json
{
  "collection_name": "pcg_guidelines",
  "query_text": "pathological systolic murmur aortic valve ejection click",
  "limit": 3,
  "score_threshold": 0.70,
  "filter": {
    "murmur_timing": "systolic"
  }
}
```

### Success Response (`200 OK`)
- **Content-Type:** `application/json`

```json
{
  "hits": [
    {
      "id": "guideline-valve-004",
      "score": 0.912,
      "payload": {
        "title": "Aortic Stenosis Auscultation Criteria",
        "guideline": "AHA/ACC Guideline for Valvular Heart Disease",
        "section": "3.1.2 Auscultation",
        "content": "Aortic stenosis presents typically with a midsystolic ejection murmur heard best at the right upper sternal border radiating to the carotids.",
        "recommended_diagnostic": "Transthoracic Echocardiogram (TTE)"
      }
    },
    {
      "id": "guideline-valve-009",
      "score": 0.785,
      "payload": {
        "title": "Mitral Regurgitation Differential",
        "guideline": "ESC Clinical Practice Guidelines",
        "section": "4.2 Differential Auscultation",
        "content": "Holosystolic murmur radiating to the axilla suggests mitral regurgitation rather than aortic outflow obstruction.",
        "recommended_diagnostic": "Color Doppler Echocardiography"
      }
    }
  ],
  "total_hits": 2
}
```

> **Advanced RAG fields (additive, optional to consumers):** with
> `PARENT_RETRIEVAL=true`, `payload.content` is the full parent page/section and
> `payload.chunk_content` is the matched child chunk; `payload.parent_id`,
> `payload.chunk_index`, and `payload.vector_score` are also present. With
> `RERANK_ENABLED=true`, results are cross-encoder reranked, `payload.rerank_score`
> is added, and `score` is the normalized rerank relevance in `[0, 1]`.

---

## 5. Agent Orchestrator ➔ LLM Server

The LLM Server (Ollama / OpenAI-compatible endpoint) provides clinical reasoning and summary generation, strictly conditioned on the Audio Engine output and Vector DB evidence.

### Request
- **Method:** `POST`
- **Path:** `/v1/chat/completions` (or `/api/chat`)
- **Content-Type:** `application/json`

```json
{
  "model": "meditron-7b",
  "temperature": 0.1,
  "max_tokens": 512,
  "messages": [
    {
      "role": "system",
      "content": "You are CardioAgent, an evidence-based clinical cardiology assistant. Provide objective summaries strictly grounded in the supplied acoustic metrics and retrieved guidelines. Never invent clinical claims or diagnose definitively."
    },
    {
      "role": "user",
      "content": "Analyze the following PCG findings:\nAcoustic Model Prediction: pathological (p=0.875, 5 windows evaluated).\nSignal Quality: clean (RMS=0.045, clipping=0.1%).\nRetrieved Guidelines: [AHA/ACC Aortic Stenosis: midsystolic ejection murmur radiating to carotids; recommends TTE].\nProvide an auscultation summary and next clinical steps."
    }
  ]
}
```

### Success Response (`200 OK`)
- **Content-Type:** `application/json`

```json
{
  "id": "chatcmpl-8f2c3d1e-9a4b",
  "object": "chat.completion",
  "created": 1795035000,
  "model": "meditron-7b",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "### Auscultation Analysis Summary\n- **Acoustic Assessment:** Pathological heart sound pattern detected across multiple temporal windows (aggregated probability: 87.5%).\n- **Signal Integrity:** Verified clean recording with minimal clipping and adequate RMS amplitude.\n- **Differential Alignment:** Acoustic profile aligns with systolic ejection murmur characteristics described in AHA/ACC valvular heart disease guidelines.\n\n### Recommended Next Steps\n1. Correlate with patient clinical history (presence of exertional dyspnea, angina, syncope).\n2. Order a confirmatory Transthoracic Echocardiogram (TTE) with Doppler interrogation to evaluate valve gradients and morphology.\n3. Auscultate secondary cardiac landmarks (axilla, carotids) to evaluate murmur radiation."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 164,
    "completion_tokens": 142,
    "total_tokens": 306
  }
}
```

### Error Response Example (`503 Service Unavailable`)
```json
{
  "error": {
    "code": "SERVICE_UNAVAILABLE",
    "message": "LLM inference worker is warming up or out of memory."
  }
}
```

---

## 7. Gateway Model Report API

The browser dashboard reads completed aggregate benchmark reports from the gateway. The configured report directory is mounted read-only; the API does not expose host paths, manifests, audio, ONNX files, or arbitrary files from that directory.

### List reports
- **Method:** `GET`
- **Path:** `/api/model-reports`
- **Success:** `200 OK`, newest completed report first.

```json
[
  {
    "id": "opaque-report-id",
    "selected_model": "custom_cnn",
    "generated_at": "2026-12-03T03:00:00+00:00",
    "model_count": 5,
    "validation_recordings": 559,
    "held_out_test_available": true
  }
]
```

Only reports containing recording-level metrics and the completed HTML report are listed. An empty array means the report directory is reachable but has no completed benchmark yet.

### Get report and chart
- **Method:** `GET /api/model-reports/{report_id}`
- **Path:** `GET /api/model-reports/{report_id}/charts/{chart_key}`
- **Chart keys:** `model_comparison`, `validation_curves`, `threshold_tradeoff`, `loss_curves`, `held_out_confusion_matrix`
- **Errors:** `404 REPORT_NOT_FOUND`, `404 REPORT_CHART_NOT_FOUND`, `503 MODEL_REPORTS_UNAVAILABLE`

The report response contains aggregate validation metrics by model, threshold sweep, held-out test metrics for the selected model (when available), and URLs for existing allowlisted PNG charts. Report IDs are opaque and do not contain candidate directory names.

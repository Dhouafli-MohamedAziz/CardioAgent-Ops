"""Pydantic v2 contracts for agent-orchestrator aligned with docs/CONTRACTS.md."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness probe response payload."""

    status: Literal["ok"]
    service: str
    version: str


class SignalQuality(BaseModel):
    """Acoustic signal integrity metrics from audio-engine."""

    rms: float = Field(ge=0.0)
    clipped_ratio: float = Field(ge=0.0, le=1.0)
    is_silent: bool


class ModelInfo(BaseModel):
    """ONNX model provenance from audio-engine."""

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)


class AudioAnalysis(BaseModel):
    """Acoustic classification block from audio-engine."""

    label: Literal["normal", "pathological"]
    probability_pathological: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    n_windows: int = Field(ge=1)
    window_probabilities: list[float]
    duration_s: float = Field(gt=0.0)
    signal_quality: SignalQuality
    model: ModelInfo


class ClinicalEvidence(BaseModel):
    """Retrieved cardiology guideline excerpt from vector-db."""

    id: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)
    source: str = Field(min_length=1)
    excerpt: str = Field(min_length=1)


class ClinicalAssessment(BaseModel):
    """Structured clinical reasoning output validated by Pydantic."""

    answer: str = Field(min_length=1, max_length=4000)
    summary: str = Field(min_length=1)
    urgency: Literal["low", "moderate", "high", "critical"]
    recommended_actions: list[str]
    citations: list[str] = Field(default_factory=list)


class Telemetry(BaseModel):
    """Per-service latency telemetry in milliseconds."""

    audio_engine_latency_ms: float = Field(ge=0.0)
    vector_db_latency_ms: float = Field(ge=0.0)
    llm_server_latency_ms: float = Field(ge=0.0)
    total_latency_ms: float = Field(ge=0.0)


class OrchestrateResponse(BaseModel):
    """Full orchestration response returned to api-gateway."""

    request_id: str = Field(min_length=1)
    status: Literal["completed"]
    audio_analysis: AudioAnalysis
    clinical_evidence: list[ClinicalEvidence]
    clinical_assessment: ClinicalAssessment
    telemetry: Telemetry

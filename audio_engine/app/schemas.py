"""Pydantic v2 response schemas for audio-engine aligned with docs/CONTRACTS.md."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness probe response payload."""

    status: Literal["ok"]
    service: str
    version: str


class SignalQuality(BaseModel):
    """Acoustic signal integrity metrics computed during preprocessing."""

    rms: float = Field(ge=0.0)
    clipped_ratio: float = Field(ge=0.0, le=1.0)
    is_silent: bool


class ModelInfo(BaseModel):
    """Provenance metadata for the exported ONNX classifier."""

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)


class PredictResponse(BaseModel):
    """Response returned by POST /predict."""

    label: Literal["normal", "pathological"]
    probability_pathological: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    n_windows: int = Field(ge=1)
    window_probabilities: list[float]
    duration_s: float = Field(gt=0.0)
    signal_quality: SignalQuality
    model: ModelInfo

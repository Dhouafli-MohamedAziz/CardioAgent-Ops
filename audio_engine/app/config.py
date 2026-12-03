"""Environment-driven configuration for the audio-engine microservice."""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Runtime, signal-processing, and training settings loaded from environment variables."""

    service_name: str = Field(default_factory=lambda: os.getenv("SERVICE_NAME", "audio-engine"))
    service_version: str = Field(default_factory=lambda: os.getenv("SERVICE_VERSION", "0.1.0"))
    environment: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # Signal preprocessing (single source of truth for training and serving)
    target_sample_rate: int = Field(
        default_factory=lambda: int(os.getenv("TARGET_SAMPLE_RATE", "2000")),
        gt=0,
    )
    window_duration_s: float = Field(
        default_factory=lambda: float(os.getenv("WINDOW_DURATION_S", "2.0")),
        gt=0.0,
    )
    window_hop_s: float = Field(
        default_factory=lambda: float(os.getenv("WINDOW_HOP_S", "1.0")),
        gt=0.0,
    )
    min_audio_duration_s: float = Field(
        default_factory=lambda: float(os.getenv("MIN_AUDIO_DURATION_S", "2.0")),
        gt=0.0,
    )
    max_file_size_bytes: int = Field(
        default_factory=lambda: int(os.getenv("MAX_FILE_SIZE_BYTES", str(10 * 1024 * 1024))),
        gt=0,
    )

    # Signal quality guardrails
    silence_rms_threshold: float = Field(
        default_factory=lambda: float(os.getenv("SILENCE_RMS_THRESHOLD", "0.005")),
        ge=0.0,
    )
    max_clipped_ratio: float = Field(
        default_factory=lambda: float(os.getenv("MAX_CLIPPED_RATIO", "0.05")),
        ge=0.0,
        le=1.0,
    )
    clip_amplitude_threshold: float = Field(
        default_factory=lambda: float(os.getenv("CLIP_AMPLITUDE_THRESHOLD", "0.99")),
        gt=0.0,
        le=1.0,
    )

    # Feature extraction parameters (MFCC & Mel Spectrogram)
    n_mfcc: int = Field(
        default_factory=lambda: int(os.getenv("N_MFCC", "20")),
        gt=0,
    )
    n_mels: int = Field(
        default_factory=lambda: int(os.getenv("N_MELS", "64")),
        gt=0,
    )
    n_fft: int = Field(
        default_factory=lambda: int(os.getenv("N_FFT", "256")),
        gt=0,
    )
    hop_length: int = Field(
        default_factory=lambda: int(os.getenv("HOP_LENGTH", "64")),
        gt=0,
    )

    # Serving & model provenance
    decision_threshold: float = Field(
        default_factory=lambda: float(os.getenv("DECISION_THRESHOLD", "0.5")),
        ge=0.0,
        le=1.0,
    )
    model_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("MODEL_DIR", "./models")),
    )
    model_file_name: str = Field(
        default_factory=lambda: os.getenv("MODEL_FILE_NAME", "cardio_model.onnx"),
    )
    model_meta_file_name: str = Field(
        default_factory=lambda: os.getenv("MODEL_META_FILE_NAME", "cardio_model_meta.json"),
    )
    mlflow_tracking_uri: str = Field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000"),
    )
    mlflow_telemetry_enabled: bool = Field(
        default_factory=lambda: os.getenv("MLFLOW_TELEMETRY_ENABLED", "false").lower()
        in {"1", "true", "yes"},
    )
    training_validation_split: float = Field(
        default_factory=lambda: float(os.getenv("TRAINING_VALIDATION_SPLIT", "0.2")),
        gt=0.0,
        lt=1.0,
    )
    training_test_split: float = Field(
        default_factory=lambda: float(os.getenv("TRAINING_TEST_SPLIT", "0.15")),
        gt=0.0,
        lt=1.0,
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached audio-engine settings."""
    return Settings()

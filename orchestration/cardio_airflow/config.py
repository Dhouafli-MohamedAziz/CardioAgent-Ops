"""Environment-backed settings for the optional Airflow training workflow."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _read_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise ValueError(f"{name} must be a boolean value")


@dataclass(frozen=True)
class WorkflowConfig:
    """Configuration needed to build, train, and validate one candidate model."""

    dataset_name: str
    dataset_source: Path
    manifest_root: Path
    feature_root: Path
    candidate_root: Path
    repository_root: Path
    training_python: Path
    training_epochs: int
    use_pretrained: bool
    tracking_uri: str
    model_file_name: str
    model_meta_file_name: str

    @classmethod
    def from_env(cls) -> WorkflowConfig:
        """Load validated workflow settings from environment variables."""
        training_epochs = int(os.getenv("CARDIO_TRAIN_EPOCHS", "8"))
        if training_epochs < 1:
            raise ValueError("CARDIO_TRAIN_EPOCHS must be greater than zero")

        dataset_name = os.getenv("CARDIO_DATASET_NAME", "ourdataset").strip()
        tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI", "http://mlflow-server:5000"
        ).strip()
        model_file_name = os.getenv("MODEL_FILE_NAME", "cardio_model.onnx").strip()
        model_meta_file_name = os.getenv(
            "MODEL_META_FILE_NAME", "cardio_model_meta.json"
        ).strip()
        if not dataset_name:
            raise ValueError("CARDIO_DATASET_NAME must not be empty")
        if not tracking_uri:
            raise ValueError("MLFLOW_TRACKING_URI must not be empty")
        if not model_file_name or not model_meta_file_name:
            raise ValueError("Model artifact file names must not be empty")

        return cls(
            dataset_name=dataset_name,
            dataset_source=Path(
                os.getenv(
                    "CARDIO_DATASET_SOURCE",
                    "/data/source/ourdataset/ourdataset/train",
                )
            ),
            manifest_root=Path(
                os.getenv(
                    "CARDIO_MANIFEST_ROOT",
                    "/data/processed/airflow/manifests",
                )
            ),
            feature_root=Path(
                os.getenv(
                    "CARDIO_FEATURE_ROOT",
                    "/data/processed/airflow/features",
                )
            ),
            candidate_root=Path(
                os.getenv(
                    "CARDIO_CANDIDATE_ROOT",
                    "/data/processed/airflow/candidates",
                )
            ),
            repository_root=Path(
                os.getenv("CARDIO_REPOSITORY_ROOT", "/opt/cardioagent")
            ),
            training_python=Path(
                os.getenv(
                    "CARDIO_TRAINING_PYTHON",
                    "/opt/cardio-venv/bin/python",
                )
            ),
            training_epochs=training_epochs,
            use_pretrained=_read_bool("CARDIO_USE_PRETRAINED", False),
            tracking_uri=tracking_uri,
            model_file_name=model_file_name,
            model_meta_file_name=model_meta_file_name,
        )

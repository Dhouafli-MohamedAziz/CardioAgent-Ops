"""ONNX Runtime inference wrapper for cardio-acoustic classification."""

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, Field

from app.config import Settings
from app.features import extract_batch_1d_features, extract_batch_mel_spectrograms
from app.schemas import ModelInfo


class ModelMetadata(BaseModel):
    """Metadata stored alongside cardio_model.onnx in cardio_model_meta.json."""

    name: str = "cardio_pcg_classifier"
    version: str = "0.1.0"
    feature_type: Literal["1d", "2d"] = "2d"
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


def _to_pathological_probabilities(raw_output: np.ndarray) -> list[float]:
    """Normalize ONNX model output (probs or logits, 1-col or 2-col) to [0, 1] floats."""
    arr = np.asarray(raw_output, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]

    if arr.shape[1] == 1:
        vals = arr[:, 0]
        if np.any(vals < 0.0) or np.any(vals > 1.0):
            vals = 1.0 / (1.0 + np.exp(-np.clip(vals, -50.0, 50.0)))
    else:
        row_sums = np.sum(arr, axis=1)
        is_probs = (
            np.all(arr >= 0.0)
            and np.all(arr <= 1.0)
            and np.allclose(row_sums, 1.0, atol=1e-3)
        )
        if not is_probs:
            shifted = arr - np.max(arr, axis=1, keepdims=True)
            exp_vals = np.exp(shifted)
            arr = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        vals = arr[:, 1]

    return [float(np.clip(v, 0.0, 1.0)) for v in vals]


class OnnxAudioClassifier:
    """CPU ONNX Runtime classifier consuming preprocessed PCG windows."""

    def __init__(
        self,
        model_path: Path,
        meta_path: Path | None = None,
        default_threshold: float = 0.5,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found at {model_path}")

        self.model_path = model_path
        self.sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

        if meta_path is not None and meta_path.is_file():
            meta_dict = json.loads(meta_path.read_text(encoding="utf-8"))
            self.metadata = ModelMetadata.model_validate(meta_dict)
        else:
            self.metadata = ModelMetadata(threshold=default_threshold)

        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_metas = self._session.get_outputs()

    @property
    def threshold(self) -> float:
        """Operating decision threshold for pathological classification."""
        return self.metadata.threshold

    def model_info(self) -> ModelInfo:
        """Return ModelInfo provenance payload."""
        return ModelInfo(
            name=self.metadata.name,
            version=self.metadata.version,
            sha256=self.sha256,
        )

    @staticmethod
    def _select_probability_output(
        outputs: list[Any], output_metas: list[Any]
    ) -> Any:
        """Select the probability tensor from sklearn/torch ONNX outputs.

        scikit-learn ONNX models typically return ``[label, probabilities]``.
        The label output is int64 and must never be treated as a probability.
        """
        for value in outputs:
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
        candidates: list[np.ndarray] = []
        for meta, value in zip(output_metas, outputs, strict=True):
            if getattr(meta, "type", "") != "tensor(float)":
                continue
            array = np.asarray(value)
            if array.ndim == 2 and array.shape[1] == 2:
                return array
            if array.ndim == 1 or (array.ndim == 2 and array.shape[1] == 1):
                candidates.append(array)
        if candidates:
            return candidates[0]
        return np.asarray(outputs[0])

    def predict_windows(
        self, windows: list[np.ndarray], settings: Settings
    ) -> tuple[list[float], float, Literal["normal", "pathological"]]:
        """Run batch inference across sliding windows and aggregate pathological probability."""
        if self.metadata.feature_type == "1d":
            batch = extract_batch_1d_features(windows, settings)
        else:
            batch = extract_batch_mel_spectrograms(windows, settings)

        outputs = self._session.run(None, {self._input_name: batch})
        raw = self._select_probability_output(outputs, self._output_metas)
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            probs = [float(np.clip(item.get(1, item.get("1", 0.0)), 0.0, 1.0)) for item in raw]
        else:
            probs = _to_pathological_probabilities(np.asarray(raw))

        agg_prob = float(np.mean(probs))
        label: Literal["normal", "pathological"] = (
            "pathological" if agg_prob >= self.threshold else "normal"
        )
        return probs, agg_prob, label

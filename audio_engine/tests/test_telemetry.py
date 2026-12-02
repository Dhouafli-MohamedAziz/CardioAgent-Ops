"""Offline tests for best-effort MLflow inference telemetry."""

import json
import urllib.error
from typing import Any, Self

from app.telemetry import log_prediction_telemetry


class _FakeResp:
    def __init__(self, body: dict[str, Any]) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None


def test_log_prediction_telemetry_posts_to_mlflow_rest(monkeypatch: Any) -> None:
    calls: list[tuple[str, str]] = []

    def fake_urlopen(req: Any, timeout: float = 1.5) -> _FakeResp:
        url = req.full_url
        calls.append((req.get_method(), url))
        if "get-by-name" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        if "experiments/create" in url:
            return _FakeResp({"experiment_id": "42"})
        if "runs/create" in url:
            return _FakeResp({"run": {"info": {"run_id": "run-abc"}}})
        return _FakeResp({})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    log_prediction_telemetry(
        "http://mlflow-server:5000",
        sha256_hash="deadbeef" * 8,
        label="pathological",
        probability=0.91,
        threshold=0.5,
        n_windows=4,
        rms=0.05,
        clipping_ratio=0.0,
        duration_s=5.0,
        inference_latency_ms=12.3,
        model_name="svm_rbf",
        model_version="0.1.0",
    )

    assert [method for method, _ in calls] == ["GET", "POST", "POST", "POST", "POST"]


def test_log_prediction_telemetry_swallows_network_errors(monkeypatch: Any) -> None:
    def failing_urlopen(req: Any, timeout: float = 1.5) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", failing_urlopen)

    # Must not raise
    log_prediction_telemetry(
        "http://mlflow-server:5000",
        sha256_hash="abcd" * 16,
        label="normal",
        probability=0.1,
        threshold=0.5,
        n_windows=2,
        rms=0.04,
        clipping_ratio=0.0,
        duration_s=3.0,
        inference_latency_ms=8.1,
        model_name="svm_rbf",
        model_version="0.1.0",
    )

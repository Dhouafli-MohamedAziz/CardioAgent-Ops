"""Best-effort MLflow REST telemetry for audio-engine inference."""

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

logger = logging.getLogger("audio_engine.telemetry")


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout_s: float = 1.5,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _get_or_create_experiment(tracking_uri: str, experiment_name: str, timeout_s: float) -> str:
    base = tracking_uri.rstrip("/")
    encoded = urllib.parse.quote(experiment_name, safe="")
    try:
        res = _http_json(
            f"{base}/api/2.0/mlflow/experiments/get-by-name?experiment_name={encoded}",
            timeout_s=timeout_s,
        )
        return str(res["experiment"]["experiment_id"])
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
    created = _http_json(
        f"{base}/api/2.0/mlflow/experiments/create",
        method="POST",
        payload={"name": experiment_name},
        timeout_s=timeout_s,
    )
    return str(created["experiment_id"])


def log_prediction_telemetry(
    tracking_uri: str,
    *,
    sha256_hash: str,
    label: str,
    probability: float,
    threshold: float,
    n_windows: int,
    rms: float,
    clipping_ratio: float,
    duration_s: float,
    inference_latency_ms: float,
    model_name: str,
    model_version: str,
    experiment_name: str = "cardioagent-pcg-inference",
    timeout_s: float = 1.5,
) -> None:
    """Log anonymized PCG inference metrics to MLflow over HTTP without failing callers."""
    if not tracking_uri.startswith(("http://", "https://")):
        return

    try:
        base = tracking_uri.rstrip("/")
        exp_id = _get_or_create_experiment(base, experiment_name, timeout_s)
        now_ms = int(time.time() * 1000)
        run_resp = _http_json(
            f"{base}/api/2.0/mlflow/runs/create",
            method="POST",
            payload={
                "experiment_id": exp_id,
                "run_name": f"predict_{sha256_hash[:12]}",
                "start_time": now_ms,
            },
            timeout_s=timeout_s,
        )
        run_id = run_resp["run"]["info"]["run_id"]
        _http_json(
            f"{base}/api/2.0/mlflow/runs/log-batch",
            method="POST",
            payload={
                "run_id": run_id,
                "params": [
                    {"key": "sha256_hash", "value": sha256_hash},
                    {"key": "label", "value": label},
                    {"key": "model_name", "value": model_name},
                    {"key": "model_version", "value": model_version},
                ],
                "metrics": [
                    {"key": "probability_pathological", "value": float(probability), "timestamp": now_ms, "step": 0},
                    {"key": "threshold", "value": float(threshold), "timestamp": now_ms, "step": 0},
                    {"key": "n_windows", "value": float(n_windows), "timestamp": now_ms, "step": 0},
                    {"key": "rms", "value": float(rms), "timestamp": now_ms, "step": 0},
                    {"key": "clipping_ratio", "value": float(clipping_ratio), "timestamp": now_ms, "step": 0},
                    {"key": "duration_s", "value": float(duration_s), "timestamp": now_ms, "step": 0},
                    {"key": "inference_latency_ms", "value": float(inference_latency_ms), "timestamp": now_ms, "step": 0},
                ],
            },
            timeout_s=timeout_s,
        )
        _http_json(
            f"{base}/api/2.0/mlflow/runs/update",
            method="POST",
            payload={
                "run_id": run_id,
                "status": "FINISHED",
                "end_time": int(time.time() * 1000),
            },
            timeout_s=timeout_s,
        )
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
        logger.debug("mlflow_telemetry_skipped error=%s", exc)

"""Best-effort MLflow REST telemetry for agent-orchestrator pipeline runs."""

import logging
import time
import urllib.parse

import httpx

logger = logging.getLogger("agent_orchestrator.telemetry")


async def _get_or_create_experiment(
    client: httpx.AsyncClient,
    base_url: str,
    experiment_name: str,
) -> str:
    encoded = urllib.parse.quote(experiment_name, safe="")
    resp = await client.get(
        f"{base_url}/api/2.0/mlflow/experiments/get-by-name?experiment_name={encoded}",
        timeout=1.5,
    )
    if resp.status_code == 200:
        return str(resp.json()["experiment"]["experiment_id"])
    created = await client.post(
        f"{base_url}/api/2.0/mlflow/experiments/create",
        json={"name": experiment_name},
        timeout=1.5,
    )
    created.raise_for_status()
    return str(created.json()["experiment_id"])


async def log_orchestration_telemetry(
    client: httpx.AsyncClient,
    tracking_uri: str,
    *,
    request_id: str,
    label: str,
    audio_engine_latency_ms: float,
    vector_db_latency_ms: float,
    llm_server_latency_ms: float,
    total_latency_ms: float,
    n_citations: int,
    experiment_name: str = "cardioagent-orchestration",
) -> None:
    """Log anonymized orchestration latency and citation counts to MLflow."""
    if not tracking_uri.startswith(("http://", "https://")):
        return

    try:
        base = tracking_uri.rstrip("/")
        exp_id = await _get_or_create_experiment(client, base, experiment_name)
        now_ms = int(time.time() * 1000)
        run_resp = await client.post(
            f"{base}/api/2.0/mlflow/runs/create",
            json={
                "experiment_id": exp_id,
                "run_name": f"orchestrate_{request_id[:12]}",
                "start_time": now_ms,
            },
            timeout=1.5,
        )
        run_resp.raise_for_status()
        run_id = run_resp.json()["run"]["info"]["run_id"]
        batch_resp = await client.post(
            f"{base}/api/2.0/mlflow/runs/log-batch",
            json={
                "run_id": run_id,
                "params": [
                    {"key": "request_id", "value": request_id},
                    {"key": "label", "value": label},
                ],
                "metrics": [
                    {"key": "audio_engine_latency_ms", "value": float(audio_engine_latency_ms), "timestamp": now_ms, "step": 0},
                    {"key": "vector_db_latency_ms", "value": float(vector_db_latency_ms), "timestamp": now_ms, "step": 0},
                    {"key": "llm_server_latency_ms", "value": float(llm_server_latency_ms), "timestamp": now_ms, "step": 0},
                    {"key": "total_latency_ms", "value": float(total_latency_ms), "timestamp": now_ms, "step": 0},
                    {"key": "n_citations", "value": float(n_citations), "timestamp": now_ms, "step": 0},
                ],
            },
            timeout=1.5,
        )
        batch_resp.raise_for_status()
        await client.post(
            f"{base}/api/2.0/mlflow/runs/update",
            json={
                "run_id": run_id,
                "status": "FINISHED",
                "end_time": int(time.time() * 1000),
            },
            timeout=1.5,
        )
    except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
        logger.debug("mlflow_telemetry_skipped error=%s", exc)

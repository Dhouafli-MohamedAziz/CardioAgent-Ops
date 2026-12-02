"""Offline tests for best-effort MLflow orchestration telemetry."""

import httpx
import pytest

from app.telemetry import log_orchestration_telemetry


@pytest.mark.anyio
async def test_log_orchestration_telemetry_posts_metrics() -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(200, json={"experiment": {"experiment_id": "7"}})
        if request.url.path.endswith("/runs/create"):
            return httpx.Response(200, json={"run": {"info": {"run_id": "run-123"}}})
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await log_orchestration_telemetry(
            client,
            "http://mlflow-server:5000",
            request_id="req-001",
            label="pathological",
            audio_engine_latency_ms=10.0,
            vector_db_latency_ms=15.0,
            llm_server_latency_ms=25.0,
            total_latency_ms=52.0,
            n_citations=2,
        )

    assert seen_paths == [
        "/api/2.0/mlflow/experiments/get-by-name",
        "/api/2.0/mlflow/runs/create",
        "/api/2.0/mlflow/runs/log-batch",
        "/api/2.0/mlflow/runs/update",
    ]


@pytest.mark.anyio
async def test_log_orchestration_telemetry_swallows_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("mlflow unreachable", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await log_orchestration_telemetry(
            client,
            "http://mlflow-server:5000",
            request_id="req-002",
            label="normal",
            audio_engine_latency_ms=5.0,
            vector_db_latency_ms=8.0,
            llm_server_latency_ms=12.0,
            total_latency_ms=26.0,
            n_citations=1,
        )

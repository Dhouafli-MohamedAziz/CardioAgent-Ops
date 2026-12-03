"""Tests for privacy-limited LangSmith telemetry."""

from typing import Any

import pytest
from langsmith.utils import LangSmithError

from app.config import Settings
from app.langsmith_telemetry import LangSmithTelemetry
from app.main import create_app


class _RecordingClient:
    def __init__(self) -> None:
        self.created: dict[str, Any] = {}
        self.updated: dict[str, Any] = {}

    async def create_run(self, **kwargs: Any) -> None:
        self.created = kwargs

    async def update_run(self, run_id: Any, **kwargs: Any) -> None:
        self.updated = {"run_id": run_id, **kwargs}


@pytest.mark.anyio
async def test_langsmith_records_only_nonclinical_workflow_metadata() -> None:
    client = _RecordingClient()
    telemetry = LangSmithTelemetry(
        client,  # type: ignore[arg-type]
        project="cardioagent-test",
        environment="test",
        service_version="0.1.0",
    )

    await telemetry.record_workflow(status="completed", duration_ms=12.345)

    assert client.created["inputs"] == {"workflow": "pcg_analysis"}
    assert client.created["metadata"] == {
        "service": "agent-orchestrator",
        "environment": "test",
        "service_version": "0.1.0",
    }
    assert client.updated["outputs"] == {
        "status": "completed",
        "duration_ms": 12.35,
    }


def test_langsmith_cannot_be_enabled_without_api_key() -> None:
    settings = Settings(langsmith_enabled=True, langsmith_api_key="")

    with pytest.raises(ValueError, match="LANGSMITH_API_KEY is required"):
        create_app(settings=settings)


class _FailingClient:
    async def create_run(self, **kwargs: Any) -> None:
        raise LangSmithError("provider unavailable")


@pytest.mark.anyio
async def test_langsmith_failure_does_not_break_request_flow(caplog: Any) -> None:
    telemetry = LangSmithTelemetry(
        _FailingClient(),  # type: ignore[arg-type]
        project="cardioagent-test",
        environment="test",
        service_version="0.1.0",
    )

    await telemetry.record_workflow(status="completed", duration_ms=10.0)

    assert "langsmith_telemetry_failed error_type=LangSmithError" in caplog.text

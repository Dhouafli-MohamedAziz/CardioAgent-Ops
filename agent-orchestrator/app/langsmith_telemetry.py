"""Privacy-limited LangSmith workflow telemetry."""

import logging
from datetime import UTC, datetime
from uuid import uuid4

from langsmith import AsyncClient
from langsmith.utils import LangSmithError

logger = logging.getLogger("agent_orchestrator.langsmith")


class LangSmithTelemetry:
    """Record operational run summaries without clinical request content."""

    def __init__(
        self,
        client: AsyncClient,
        *,
        project: str,
        environment: str,
        service_version: str,
    ) -> None:
        self._client = client
        self._project = project
        self._metadata = {
            "service": "agent-orchestrator",
            "environment": environment,
            "service_version": service_version,
        }

    async def record_workflow(
        self,
        *,
        status: str,
        duration_ms: float,
    ) -> None:
        """Send a run containing only workflow identity, status, and duration."""
        run_id = uuid4()
        started_at = datetime.now(UTC)
        try:
            await self._client.create_run(
                name="pcg_analysis",
                inputs={"workflow": "pcg_analysis"},
                run_type="chain",
                project_name=self._project,
                id=run_id,
                start_time=started_at,
                metadata=self._metadata,
            )
            await self._client.update_run(
                run_id,
                outputs={
                    "status": status,
                    "duration_ms": round(duration_ms, 2),
                },
                end_time=datetime.now(UTC),
            )
        except LangSmithError as exc:
            logger.warning(
                "langsmith_telemetry_failed error_type=%s", type(exc).__name__
            )

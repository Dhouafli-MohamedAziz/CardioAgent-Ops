"""CardioAgent-Ops Multi-Agent Orchestrator FastAPI application."""

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.config import Settings, get_settings
from app.errors import OrchestratorError, register_exception_handlers
from app.graph import OrchestratorState, build_orchestrator_graph
from app.schemas import (
    AudioAnalysis,
    ClinicalAssessment,
    ClinicalEvidence,
    HealthResponse,
    OrchestrateResponse,
    Telemetry,
)
from app.telemetry import log_orchestration_telemetry

logger = logging.getLogger("agent_orchestrator")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def get_graph(request: Request) -> Any:
    """Return the compiled LangGraph StateGraph."""
    return request.app.state.graph


def _assemble_response(
    request_id: str,
    final_state: OrchestratorState,
    total_latency_ms: float,
) -> OrchestrateResponse:
    return OrchestrateResponse(
        request_id=request_id,
        status="completed",
        audio_analysis=AudioAnalysis.model_validate(final_state["audio_analysis"]),
        clinical_evidence=[
            ClinicalEvidence.model_validate(item)
            for item in final_state.get("clinical_evidence", [])
        ],
        clinical_assessment=ClinicalAssessment.model_validate(
            final_state["clinical_assessment"]
        ),
        telemetry=Telemetry(
            audio_engine_latency_ms=float(final_state.get("audio_engine_latency_ms", 0.0)),
            vector_db_latency_ms=float(final_state.get("vector_db_latency_ms", 0.0)),
            llm_server_latency_ms=float(final_state.get("llm_server_latency_ms", 0.0)),
            total_latency_ms=round(total_latency_ms, 2),
        ),
    )


def create_app(
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create and configure the Agent Orchestrator FastAPI application."""
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.request_timeout_s)
        )
        application.state.settings = cfg
        application.state.http_client = client
        application.state.graph = build_orchestrator_graph(client, cfg)
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()

    application = FastAPI(
        title="CardioAgent-Ops Agent Orchestrator",
        version=cfg.service_version,
        lifespan=lifespan,
    )
    register_exception_handlers(application)

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Liveness probe endpoint."""
        return HealthResponse(
            status="ok",
            service=cfg.service_name,
            version=cfg.service_version,
        )

    @application.post("/api/v1/orchestrate", response_model=None)
    async def orchestrate(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        compiled_graph: Annotated[Any, Depends(get_graph)],
        session_id: Annotated[str | None, Form()] = None,
        anonymized_patient_hash: Annotated[str | None, Form()] = None,
        prompt: Annotated[str | None, Form()] = None,
        accept: Annotated[str | None, Header(alias="Accept")] = None,
    ) -> OrchestrateResponse | StreamingResponse:
        """Execute the 3-agent LangGraph pipeline and return JSON or SSE stream."""
        audio_bytes = await file.read()
        if not audio_bytes:
            raise OrchestratorError(400, "EMPTY_FILE", "Audio payload contains 0 bytes.")

        request_id = session_id or str(uuid.uuid4())
        initial_state: OrchestratorState = {
            "audio_bytes": audio_bytes,
            "prompt": prompt,
        }

        if accept and "text/event-stream" in accept.lower():
            async def event_stream() -> AsyncIterator[bytes]:
                t0 = time.perf_counter()
                merged_state: OrchestratorState = dict(initial_state)
                async for event in compiled_graph.astream(initial_state):
                    for node_name, node_output in event.items():
                        merged_state.update(node_output)
                        payload = json.dumps({"stage": node_name, "data": node_output})
                        yield f"event: {node_name}\ndata: {payload}\n\n".encode()
                total_ms = (time.perf_counter() - t0) * 1000.0
                final_resp = _assemble_response(request_id, merged_state, total_ms)
                yield (
                    f"event: completed\ndata: {final_resp.model_dump_json()}\n\n"
                ).encode()

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        t0 = time.perf_counter()
        final_state: OrchestratorState = await compiled_graph.ainvoke(initial_state)
        total_ms = (time.perf_counter() - t0) * 1000.0
        response = _assemble_response(request_id, final_state, total_ms)

        if cfg.mlflow_telemetry_enabled:
            await log_orchestration_telemetry(
                request.app.state.http_client,
                cfg.mlflow_tracking_uri,
                request_id=request_id,
                label=response.audio_analysis.label,
                audio_engine_latency_ms=response.telemetry.audio_engine_latency_ms,
                vector_db_latency_ms=response.telemetry.vector_db_latency_ms,
                llm_server_latency_ms=response.telemetry.llm_server_latency_ms,
                total_latency_ms=response.telemetry.total_latency_ms,
                n_citations=len(response.clinical_assessment.citations),
            )

        logger.info(
            "orchestration_completed request_id=%s patient_hash=%s label=%s total_ms=%.2f",
            request_id,
            anonymized_patient_hash or "none",
            response.audio_analysis.label,
            response.telemetry.total_latency_ms,
        )
        return response

    return application


app = create_app()

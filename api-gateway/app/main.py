"""CardioAgent-Ops API Gateway FastAPI application."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.client import OrchestratorClient
from app.config import Settings, get_settings
from app.errors import GatewayError, register_exception_handlers
from app.guardrails import (
    RateLimiter,
    WavMetadata,
    validate_patient_hash,
    validate_prompt,
    validate_session_id,
    validate_wav_bytes,
    verify_api_key,
)
from app.schemas import HealthResponse, OrchestrateResponse

logger = logging.getLogger("api_gateway")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def get_rate_limiter(request: Request) -> RateLimiter:
    """Return the application-scoped RateLimiter instance."""
    return request.app.state.rate_limiter


def get_orchestrator_client(request: Request) -> OrchestratorClient:
    """Return the application-scoped OrchestratorClient instance."""
    return request.app.state.orchestrator_client


def create_app(
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI API Gateway application."""
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.request_timeout_s)
        )
        application.state.settings = cfg
        application.state.rate_limiter = RateLimiter(
            max_requests=cfg.rate_limit_requests,
            window_seconds=cfg.rate_limit_window_s,
        )
        application.state.orchestrator_client = OrchestratorClient(
            http_client=client,
            base_url=cfg.orchestrator_url,
        )
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()

    application = FastAPI(
        title="CardioAgent-Ops API Gateway",
        version=cfg.service_version,
        lifespan=lifespan,
    )
    register_exception_handlers(application)

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.is_dir():
        application.mount(
            "/static",
            StaticFiles(directory=str(static_dir)),
            name="static",
        )

        @application.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            """Serve the CardioAgent-Ops clinical web dashboard."""
            return FileResponse(static_dir / "index.html")

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Liveness probe endpoint."""
        return HealthResponse(
            status="ok",
            service=cfg.service_name,
            version=cfg.service_version,
        )

    async def _validate_request(
        request: Request,
        file: UploadFile,
        session_id: str | None,
        anonymized_patient_hash: str | None,
        prompt: str | None,
        x_api_key: str | None,
        rate_limiter: RateLimiter,
    ) -> tuple[bytes, WavMetadata, str | None, str | None, str | None]:
        verify_api_key(x_api_key, cfg)
        client_host = request.client.host if request.client else "unknown"
        rate_limiter.check(client_host)

        clean_session = validate_session_id(session_id)
        clean_hash = validate_patient_hash(anonymized_patient_hash)
        clean_prompt = validate_prompt(prompt, cfg.max_prompt_length)

        data = await file.read()
        wav_meta = validate_wav_bytes(data, cfg)

        # Privacy rule: log only SHA-256 hash and acoustic metadata, never raw audio or filenames.
        logger.info(
            "validated_pcg_request sha256=%s size_bytes=%d duration_s=%.2f sample_rate=%d channels=%d",
            wav_meta.sha256_hash,
            wav_meta.size_bytes,
            wav_meta.duration_s,
            wav_meta.sample_rate,
            wav_meta.channels,
        )
        return data, wav_meta, clean_session, clean_hash, clean_prompt

    @application.post("/analyze_pcg", response_model=OrchestrateResponse)
    async def analyze_pcg(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        rate_limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
        orchestrator: Annotated[OrchestratorClient, Depends(get_orchestrator_client)],
        session_id: Annotated[str | None, Form()] = None,
        anonymized_patient_hash: Annotated[str | None, Form()] = None,
        prompt: Annotated[str | None, Form()] = None,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> OrchestrateResponse:
        """Validate PCG WAV audio and delegate clinical analysis to agent-orchestrator."""
        data, _, clean_session, clean_hash, clean_prompt = await _validate_request(
            request=request,
            file=file,
            session_id=session_id,
            anonymized_patient_hash=anonymized_patient_hash,
            prompt=prompt,
            x_api_key=x_api_key,
            rate_limiter=rate_limiter,
        )
        return await orchestrator.orchestrate(
            audio_bytes=data,
            session_id=clean_session,
            anonymized_patient_hash=clean_hash,
            prompt=clean_prompt,
        )

    @application.post("/analyze_pcg/stream")
    async def analyze_pcg_stream(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        rate_limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
        orchestrator: Annotated[OrchestratorClient, Depends(get_orchestrator_client)],
        session_id: Annotated[str | None, Form()] = None,
        anonymized_patient_hash: Annotated[str | None, Form()] = None,
        prompt: Annotated[str | None, Form()] = None,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> StreamingResponse:
        """Validate PCG WAV audio and stream real-time SSE tokens from agent-orchestrator."""
        if not cfg.enable_streaming:
            raise GatewayError(
                404,
                "STREAMING_DISABLED",
                "SSE streaming is disabled on this gateway instance.",
            )
        data, _, clean_session, clean_hash, clean_prompt = await _validate_request(
            request=request,
            file=file,
            session_id=session_id,
            anonymized_patient_hash=anonymized_patient_hash,
            prompt=prompt,
            x_api_key=x_api_key,
            rate_limiter=rate_limiter,
        )
        return StreamingResponse(
            orchestrator.stream_orchestrate(
                audio_bytes=data,
                session_id=clean_session,
                anonymized_patient_hash=clean_hash,
                prompt=clean_prompt,
            ),
            media_type="text/event-stream",
        )

    return application


app = create_app()
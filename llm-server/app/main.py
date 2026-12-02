"""CardioAgent-Ops Sovereign LLM Server FastAPI application."""

import logging
from contextlib import asynccontextmanager
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import StreamingResponse

from app.backend import GroundedLocalBackend, LLMBackend, OllamaProxyBackend
from app.config import Settings, get_settings
from app.errors import register_exception_handlers
from app.schemas import ChatCompletionRequest, ChatCompletionResponse, HealthResponse

logger = logging.getLogger("llm_server")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def get_backend(request: Request) -> LLMBackend:
    """Return the application-scoped LLMBackend instance."""
    return request.app.state.backend


def create_app(
    settings: Settings | None = None,
    backend: LLMBackend | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create and configure the LLM Server FastAPI application."""
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        owns_client = http_client is None and cfg.llm_backend.lower() == "ollama"
        client: httpx.AsyncClient | None = http_client
        if backend is not None:
            active_backend: LLMBackend = backend
        elif cfg.llm_backend.lower() == "ollama":
            client = client or httpx.AsyncClient(
                timeout=httpx.Timeout(cfg.request_timeout_s)
            )
            active_backend = OllamaProxyBackend(
                http_client=client,
                base_url=cfg.ollama_base_url,
            )
        else:
            active_backend = GroundedLocalBackend()

        application.state.settings = cfg
        application.state.backend = active_backend
        try:
            yield
        finally:
            if owns_client and client is not None:
                await client.aclose()

    application = FastAPI(
        title="CardioAgent-Ops LLM Server",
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
            backend=cfg.llm_backend,
            model=cfg.default_model,
        )

    @application.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        payload: ChatCompletionRequest,
        active_backend: Annotated[LLMBackend, Depends(get_backend)],
    ) -> ChatCompletionResponse | StreamingResponse:
        """OpenAI-compatible chat completion endpoint (JSON or SSE streaming)."""
        if payload.stream:
            return StreamingResponse(
                active_backend.stream_complete(payload),
                media_type="text/event-stream",
            )
        result = await active_backend.complete(payload)
        logger.info(
            "llm_completion model=%s prompt_tokens=%d completion_tokens=%d",
            result.model,
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
        )
        return result

    return application


app = create_app()

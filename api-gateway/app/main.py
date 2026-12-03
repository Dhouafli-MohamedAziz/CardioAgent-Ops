"""CardioAgent-Ops API Gateway FastAPI application."""

import hashlib
import json
import logging
import re
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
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
_REPORT_ID_PATTERN = re.compile(r"[0-9a-f]{16}")
_REPORT_CHARTS = {
    "model_comparison": "model_comparison.png",
    "validation_curves": "validation_curves.png",
    "threshold_tradeoff": "threshold_tradeoff.png",
    "loss_curves": "loss_curves.png",
    "held_out_confusion_matrix": "held_out_confusion_matrix.png",
}


def _report_id(report_dir: Path, report_root: Path) -> str:
    """Create an opaque identifier without exposing a host path or run identifier."""
    relative_name = report_dir.relative_to(report_root).as_posix()
    return hashlib.sha256(relative_name.encode("utf-8")).hexdigest()[:16]


def _report_directories(report_root: Path) -> list[Path]:
    """Find only direct report bundles under the configured, read-only report root."""
    if not report_root.is_dir():
        raise GatewayError(
            503,
            "MODEL_REPORTS_UNAVAILABLE",
            "The benchmark report folder is unavailable.",
        )

    report_dirs = (
        [report_root]
        if (report_root / "benchmark_report.json").is_file()
        else []
    )
    report_dirs.extend(
        entry
        for entry in report_root.iterdir()
        if entry.is_dir() and not entry.is_symlink()
    )
    return report_dirs


def _load_complete_report(report_dir: Path) -> dict[str, Any] | None:
    """Read an aggregate report only after its HTML completion marker exists."""
    report_path = report_dir / "benchmark_report.json"
    if not report_path.is_file() or not (report_dir / "benchmark_report.html").is_file():
        return None

    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("benchmark_report_invalid")
        return None

    if (
        not isinstance(payload, dict)
        or payload.get("evaluation_unit") != "recording"
        or not isinstance(payload.get("models"), list)
        or not payload["models"]
        or not isinstance(payload.get("selected_model"), str)
        or not isinstance(payload.get("validation_recordings"), int)
    ):
        logger.warning("benchmark_report_invalid")
        return None
    return payload


def _find_report(
    report_root: Path,
    report_id: str,
) -> tuple[Path, dict[str, Any]]:
    """Resolve an opaque report id within the configured directory."""
    if not _REPORT_ID_PATTERN.fullmatch(report_id):
        raise GatewayError(404, "REPORT_NOT_FOUND", "Benchmark report was not found.")

    for report_dir in _report_directories(report_root):
        if _report_id(report_dir, report_root) != report_id:
            continue
        payload = _load_complete_report(report_dir)
        if payload is not None:
            return report_dir, payload
        break
    raise GatewayError(404, "REPORT_NOT_FOUND", "Benchmark report was not found.")


def _report_timestamp(report_dir: Path) -> str:
    """Return report file time in UTC for sorting and display."""
    timestamp = (report_dir / "benchmark_report.json").stat().st_mtime
    return datetime.fromtimestamp(timestamp, UTC).isoformat()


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
        async def index() -> HTMLResponse:
            """Serve the CardioAgent-Ops clinical web dashboard."""
            html = (static_dir / "index.html").read_text(encoding="utf-8")
            for asset_name in ("styles.css", "app.js"):
                asset_version = (static_dir / asset_name).stat().st_mtime_ns
                html = html.replace(
                    f"/static/{asset_name}",
                    f"/static/{asset_name}?v={asset_version}",
                )
            return HTMLResponse(
                html,
                headers={"Cache-Control": "no-cache"},
            )

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Liveness probe endpoint."""
        return HealthResponse(
            status="ok",
            service=cfg.service_name,
            version=cfg.service_version,
        )

    @application.get("/api/model-reports")
    async def list_model_reports() -> list[dict[str, Any]]:
        """List completed aggregate benchmark reports without exposing host paths."""
        reports: list[dict[str, Any]] = []
        for report_dir in _report_directories(cfg.benchmark_report_dir):
            payload = _load_complete_report(report_dir)
            if payload is None:
                continue
            reports.append(
                {
                    "id": _report_id(report_dir, cfg.benchmark_report_dir),
                    "selected_model": payload["selected_model"],
                    "generated_at": _report_timestamp(report_dir),
                    "model_count": len(payload["models"]),
                    "validation_recordings": payload["validation_recordings"],
                    "held_out_test_available": isinstance(
                        payload.get("held_out_test"), dict
                    ),
                }
            )
        return sorted(reports, key=lambda report: report["generated_at"], reverse=True)

    @application.get("/api/model-reports/{report_id}")
    async def get_model_report(report_id: str) -> dict[str, Any]:
        """Return aggregate metrics and URLs for allowlisted report charts."""
        report_dir, payload = _find_report(cfg.benchmark_report_dir, report_id)
        report = payload.copy()
        report.pop("plots", None)
        report["report_id"] = report_id
        report["generated_at"] = _report_timestamp(report_dir)
        report["chart_urls"] = {
            chart_key: f"/api/model-reports/{report_id}/charts/{chart_key}"
            for chart_key, filename in _REPORT_CHARTS.items()
            if (report_dir / filename).is_file()
        }
        return report

    @application.get("/api/model-reports/{report_id}/charts/{chart_key}")
    async def get_model_report_chart(report_id: str, chart_key: str) -> FileResponse:
        """Serve only named PNG charts from a completed benchmark report."""
        report_dir, _ = _find_report(cfg.benchmark_report_dir, report_id)
        filename = _REPORT_CHARTS.get(chart_key)
        if filename is None:
            raise GatewayError(404, "REPORT_CHART_NOT_FOUND", "Report chart was not found.")
        chart_path = report_dir / filename
        if not chart_path.is_file():
            raise GatewayError(404, "REPORT_CHART_NOT_FOUND", "Report chart was not found.")
        return FileResponse(chart_path, media_type="image/png")

    async def _validate_request(
        request: Request,
        file: UploadFile,
        session_id: str | None,
        anonymized_patient_hash: str | None,
        prompt: str | None,
        question: str | None,
        x_api_key: str | None,
        rate_limiter: RateLimiter,
    ) -> tuple[bytes, WavMetadata, str | None, str | None, str | None, str | None]:
        verify_api_key(x_api_key, cfg)
        client_host = request.client.host if request.client else "unknown"
        rate_limiter.check(client_host)

        clean_session = validate_session_id(session_id)
        clean_hash = validate_patient_hash(anonymized_patient_hash)
        clean_prompt = validate_prompt(prompt, cfg.max_prompt_length)
        clean_question = validate_prompt(question, cfg.max_prompt_length)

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
        return data, wav_meta, clean_session, clean_hash, clean_prompt, clean_question

    @application.post("/analyze_pcg", response_model=OrchestrateResponse)
    async def analyze_pcg(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        rate_limiter: Annotated[RateLimiter, Depends(get_rate_limiter)],
        orchestrator: Annotated[OrchestratorClient, Depends(get_orchestrator_client)],
        session_id: Annotated[str | None, Form()] = None,
        anonymized_patient_hash: Annotated[str | None, Form()] = None,
        prompt: Annotated[str | None, Form()] = None,
        question: Annotated[str | None, Form()] = None,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> OrchestrateResponse:
        """Validate PCG WAV audio and delegate clinical analysis to agent-orchestrator."""
        data, _, clean_session, clean_hash, clean_prompt, clean_question = await _validate_request(
            request=request,
            file=file,
            session_id=session_id,
            anonymized_patient_hash=anonymized_patient_hash,
            prompt=prompt,
            question=question,
            x_api_key=x_api_key,
            rate_limiter=rate_limiter,
        )
        return await orchestrator.orchestrate(
            audio_bytes=data,
            session_id=clean_session,
            anonymized_patient_hash=clean_hash,
            prompt=clean_prompt,
            question=clean_question,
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
        question: Annotated[str | None, Form()] = None,
        x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    ) -> StreamingResponse:
        """Validate PCG WAV audio and stream real-time SSE tokens from agent-orchestrator."""
        if not cfg.enable_streaming:
            raise GatewayError(
                404,
                "STREAMING_DISABLED",
                "SSE streaming is disabled on this gateway instance.",
            )
        data, _, clean_session, clean_hash, clean_prompt, clean_question = await _validate_request(
            request=request,
            file=file,
            session_id=session_id,
            anonymized_patient_hash=anonymized_patient_hash,
            prompt=prompt,
            question=question,
            x_api_key=x_api_key,
            rate_limiter=rate_limiter,
        )
        return StreamingResponse(
            orchestrator.stream_orchestrate(
                audio_bytes=data,
                session_id=clean_session,
                anonymized_patient_hash=clean_hash,
                prompt=clean_prompt,
                question=clean_question,
            ),
            media_type="text/event-stream",
        )

    return application


app = create_app()
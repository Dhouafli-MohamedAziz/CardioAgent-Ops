"""CardioAgent-Ops Audio Engine FastAPI application."""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, Request, UploadFile

from app.config import Settings, get_settings
from app.errors import AudioEngineError, register_exception_handlers
from app.inference import OnnxAudioClassifier
from app.preprocessing import preprocess_wav_bytes
from app.schemas import HealthResponse, PredictResponse
from app.telemetry import log_prediction_telemetry

logger = logging.getLogger("audio_engine")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def get_classifier(request: Request) -> OnnxAudioClassifier:
    """Return loaded OnnxAudioClassifier or raise 503 SERVICE_UNAVAILABLE."""
    classifier: OnnxAudioClassifier | None = request.app.state.classifier
    if classifier is None:
        raise AudioEngineError(
            503,
            "SERVICE_UNAVAILABLE",
            "ONNX acoustic classifier is not loaded.",
        )
    return classifier


def create_app(
    settings: Settings | None = None,
    classifier: OnnxAudioClassifier | None = None,
) -> FastAPI:
    """Create and configure the Audio Engine FastAPI application."""
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.settings = cfg
        if classifier is not None:
            application.state.classifier = classifier
        else:
            model_path = cfg.model_dir / cfg.model_file_name
            meta_path = cfg.model_dir / cfg.model_meta_file_name
            if model_path.is_file():
                application.state.classifier = OnnxAudioClassifier(
                    model_path=model_path,
                    meta_path=meta_path,
                    default_threshold=cfg.decision_threshold,
                )
            else:
                logger.warning("onnx_model_missing path=%s", model_path)
                application.state.classifier = None
        yield

    application = FastAPI(
        title="CardioAgent-Ops Audio Engine",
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

    @application.post("/predict", response_model=PredictResponse)
    async def predict(
        file: Annotated[UploadFile, File(...)],
        loaded_classifier: Annotated[OnnxAudioClassifier, Depends(get_classifier)],
    ) -> PredictResponse:
        """Preprocess PCG WAV audio and run ONNX Runtime classification."""
        t0 = time.perf_counter()
        data = await file.read()
        pre = preprocess_wav_bytes(data, cfg)
        window_probs, agg_prob, label = loaded_classifier.predict_windows(
            pre.windows, cfg
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        model_info = loaded_classifier.model_info()

        # Privacy rule: log only SHA-256 hash and acoustic metrics, never raw audio or filenames.
        logger.info(
            "pcg_prediction sha256=%s duration_s=%.2f n_windows=%d rms=%.4f label=%s prob=%.4f",
            pre.sha256_hash,
            pre.duration_s,
            len(pre.windows),
            pre.signal_quality.rms,
            label,
            agg_prob,
        )

        if cfg.mlflow_telemetry_enabled:
            asyncio.create_task(
                asyncio.to_thread(
                    log_prediction_telemetry,
                    cfg.mlflow_tracking_uri,
                    sha256_hash=pre.sha256_hash,
                    label=label,
                    probability=agg_prob,
                    threshold=loaded_classifier.threshold,
                    n_windows=len(pre.windows),
                    rms=pre.signal_quality.rms,
                    clipping_ratio=pre.signal_quality.clipping_ratio,
                    duration_s=pre.duration_s,
                    inference_latency_ms=latency_ms,
                    model_name=model_info.name,
                    model_version=model_info.version,
                )
            )

        return PredictResponse(
            label=label,
            probability_pathological=agg_prob,
            threshold=loaded_classifier.threshold,
            n_windows=len(pre.windows),
            window_probabilities=window_probs,
            duration_s=pre.duration_s,
            signal_quality=pre.signal_quality,
            model=model_info,
        )

    return application


app = create_app()

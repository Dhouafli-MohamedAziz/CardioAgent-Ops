"""Offline API and ONNX Runtime tests for audio-engine."""

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from app.config import Settings
from app.inference import OnnxAudioClassifier
from app.main import create_app
from app.preprocessing import preprocess_wav_bytes
from tests.test_audio import make_synthetic_wav


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio backend for anyio async tests."""
    return "asyncio"


def _build_tiny_2d_onnx(path: Path, bias: float = 2.0) -> None:
    """Create a tiny valid ONNX model taking (N, 1, 64, 63) -> sigmoid probability (N, 1)."""
    x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, 1, 64, 63])
    y_info = helper.make_tensor_value_info("prob", TensorProto.FLOAT, [None, 1])

    bias_tensor = helper.make_tensor(
        "bias_const", TensorProto.FLOAT, [1], [bias]
    )
    pool_node = helper.make_node(
        "GlobalAveragePool",
        inputs=["input"],
        outputs=["pooled"],
    )
    flatten_node = helper.make_node(
        "Flatten",
        inputs=["pooled"],
        outputs=["flat_mean"],
        axis=1,
    )
    add_node = helper.make_node(
        "Add",
        inputs=["flat_mean", "bias_const"],
        outputs=["logit"],
    )
    sigmoid_node = helper.make_node(
        "Sigmoid",
        inputs=["logit"],
        outputs=["prob"],
    )
    graph = helper.make_graph(
        [pool_node, flatten_node, add_node, sigmoid_node],
        "tiny_2d_pcg",
        [x_info],
        [y_info],
        initializer=[bias_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


def _build_tiny_1d_onnx(path: Path, feature_dim: int = 84) -> None:
    """Create a tiny valid ONNX model taking (N, D) -> 2-class logits (N, 2)."""
    x_info = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, feature_dim])
    y_info = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, 2])

    w = np.zeros((feature_dim, 2), dtype=np.float32)
    b = np.array([1.5, -1.5], dtype=np.float32)
    w_tensor = helper.make_tensor("W", TensorProto.FLOAT, [feature_dim, 2], w.flatten().tolist())
    b_tensor = helper.make_tensor("B", TensorProto.FLOAT, [2], b.tolist())

    matmul = helper.make_node("MatMul", inputs=["input", "W"], outputs=["xw"])
    add = helper.make_node("Add", inputs=["xw", "B"], outputs=["logits"])
    graph = helper.make_graph(
        [matmul, add],
        "tiny_1d_pcg",
        [x_info],
        [y_info],
        initializer=[w_tensor, b_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


@asynccontextmanager
async def _async_client(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        yield client


@pytest.mark.anyio
async def test_health_endpoint(tmp_path: Path) -> None:
    settings = Settings(model_dir=tmp_path)
    async with _async_client(settings) as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["service"] == "audio-engine"


@pytest.mark.anyio
async def test_predict_missing_model_returns_503(tmp_path: Path) -> None:
    settings = Settings(model_dir=tmp_path)
    wav_bytes = make_synthetic_wav(duration_s=3.0, sample_rate=2000)
    async with _async_client(settings) as client:
        resp = await client.post(
            "/predict",
            files={"file": ("patient_a.wav", wav_bytes, "audio/wav")},
        )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "SERVICE_UNAVAILABLE"


@pytest.mark.anyio
async def test_predict_2d_onnx_success_and_privacy(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    model_path = tmp_path / "cardio_model.onnx"
    meta_path = tmp_path / "cardio_model_meta.json"
    _build_tiny_2d_onnx(model_path, bias=2.0)
    meta_path.write_text(
        json.dumps(
            {
                "name": "cardio_pcg_classifier",
                "version": "1.0.0",
                "feature_type": "2d",
                "threshold": 0.5,
            }
        ),
        encoding="utf-8",
    )

    settings = Settings(model_dir=tmp_path)
    wav_bytes = make_synthetic_wav(duration_s=4.0, sample_rate=4000, channels=2)

    with caplog.at_level(logging.INFO, logger="audio_engine"):
        async with _async_client(settings) as client:
            resp = await client.post(
                "/predict",
                files={"file": ("patient_jane_doe.wav", wav_bytes, "audio/wav")},
            )

    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "pathological"
    assert 0.5 <= body["probability_pathological"] <= 1.0
    assert body["n_windows"] == 3
    assert len(body["window_probabilities"]) == 3
    assert body["signal_quality"]["is_silent"] is False
    assert body["model"]["name"] == "cardio_pcg_classifier"
    assert len(body["model"]["sha256"]) == 64
    assert "patient_jane_doe" not in caplog.text
    assert "sha256=" in caplog.text


@pytest.mark.anyio
async def test_predict_with_telemetry_enabled_returns_200(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "cardio_model.onnx"
    meta_path = tmp_path / "cardio_model_meta.json"
    _build_tiny_2d_onnx(model_path, bias=2.0)
    meta_path.write_text(
        json.dumps(
            {
                "name": "cardio_pcg_classifier",
                "version": "1.0.0",
                "feature_type": "2d",
                "threshold": 0.5,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "app.main.log_prediction_telemetry",
        lambda *args, **kwargs: None,
    )

    settings = Settings(
        model_dir=tmp_path,
        mlflow_telemetry_enabled=True,
        mlflow_tracking_uri="http://mlflow-test:5000",
    )
    wav_bytes = make_synthetic_wav(duration_s=4.0, sample_rate=4000, channels=2)

    async with _async_client(settings) as client:
        resp = await client.post(
            "/predict",
            files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        )

    assert resp.status_code == 200
    assert resp.json()["signal_quality"]["clipped_ratio"] >= 0.0


def test_committed_svm_onnx_returns_probabilities() -> None:
    model_dir = Path(__file__).resolve().parents[1] / "models"
    model_path = model_dir / "cardio_model.onnx"
    meta_path = model_dir / "cardio_model_meta.json"
    if not model_path.is_file():
        pytest.skip("committed ONNX model not available")

    classifier = OnnxAudioClassifier(model_path=model_path, meta_path=meta_path)
    settings = Settings()
    wav_bytes = make_synthetic_wav(duration_s=3.0, sample_rate=2000, freq_hz=120.0)
    pre = preprocess_wav_bytes(wav_bytes, settings)
    probs, aggregated, label = classifier.predict_windows(pre.windows, settings)

    assert all(0.0 <= probability <= 1.0 for probability in probs)
    assert any(0.0 < probability < 1.0 for probability in probs)
    assert 0.0 <= aggregated <= 1.0
    assert label in {"normal", "pathological"}


@pytest.mark.anyio
async def test_predict_1d_onnx_normal(tmp_path: Path) -> None:
    model_path = tmp_path / "cardio_model.onnx"
    meta_path = tmp_path / "cardio_model_meta.json"
    _build_tiny_1d_onnx(model_path, feature_dim=84)
    meta_path.write_text(
        json.dumps(
            {
                "name": "svm_rbf_pcg",
                "version": "1.0.0",
                "feature_type": "1d",
                "threshold": 0.5,
            }
        ),
        encoding="utf-8",
    )

    settings = Settings(model_dir=tmp_path)
    wav_bytes = make_synthetic_wav(duration_s=3.0, sample_rate=2000)

    async with _async_client(settings) as client:
        resp = await client.post(
            "/predict",
            files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "normal"
    assert body["probability_pathological"] < 0.5
    assert body["n_windows"] == 2


@pytest.mark.anyio
async def test_predict_error_responses_match_contract(tmp_path: Path) -> None:
    model_path = tmp_path / "cardio_model.onnx"
    _build_tiny_2d_onnx(model_path)
    settings = Settings(model_dir=tmp_path)

    silent_wav = make_synthetic_wav(duration_s=3.0, sample_rate=2000, amplitude=0.0005)
    async with _async_client(settings) as client:
        empty_resp = await client.post(
            "/predict",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        silent_resp = await client.post(
            "/predict",
            files={"file": ("silent.wav", silent_wav, "audio/wav")},
        )

    assert empty_resp.status_code == 400
    assert empty_resp.json()["error"]["code"] == "EMPTY_FILE"
    assert silent_resp.status_code == 422
    assert silent_resp.json()["error"]["code"] == "SIGNAL_DEGRADED"

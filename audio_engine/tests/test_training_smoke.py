"""Offline smoke test for the 5-algorithm training benchmark and ONNX export."""

import json
from pathlib import Path

from mlflow.tracking import MlflowClient

from app.config import Settings
from app.inference import OnnxAudioClassifier
from app.preprocessing import preprocess_wav_bytes
from tests.test_audio import make_synthetic_wav
from training.dataset import build_dataset_splits
from training.train_benchmark import run_benchmark


def test_5_model_benchmark_and_onnx_roundtrip(tmp_path: Path) -> None:
    data_dir = tmp_path / "dataset"
    normal_dir = data_dir / "normal"
    abnormal_dir = data_dir / "abnormal"
    normal_dir.mkdir(parents=True)
    abnormal_dir.mkdir(parents=True)

    for idx in range(5):
        (normal_dir / f"n_{idx}.wav").write_bytes(
            make_synthetic_wav(duration_s=2.5, sample_rate=2000, freq_hz=50.0)
        )
        (abnormal_dir / f"a_{idx}.wav").write_bytes(
            make_synthetic_wav(duration_s=2.5, sample_rate=2000, freq_hz=220.0)
        )

    settings = Settings(model_dir=tmp_path / "models")
    splits = build_dataset_splits(data_dir=data_dir, settings=settings, val_size=0.4, seed=42)

    tracking_uri = (tmp_path / "mlruns").resolve().as_uri()
    best, results = run_benchmark(
        splits=splits,
        settings=settings,
        tracking_uri=tracking_uri,
        experiment_name="test-smoke-benchmark",
        epochs=1,
        batch_size=4,
        use_pretrained=False,
        output_dir=settings.model_dir,
    )

    assert len(results) == 5
    assert {r.name for r in results} == {
        "decision_tree",
        "svm_rbf",
        "custom_cnn",
        "resnet18_transfer",
        "transformer_cnn_hybrid",
    }

    onnx_path = settings.model_dir / settings.model_file_name
    meta_path = settings.model_dir / settings.model_meta_file_name
    assert onnx_path.is_file()
    assert meta_path.is_file()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["name"] == best.name

    # Verify the exported ONNX deliverable loads cleanly in the serving classifier
    classifier = OnnxAudioClassifier(model_path=onnx_path, meta_path=meta_path)
    sample_wav = make_synthetic_wav(duration_s=3.0, sample_rate=2000, freq_hz=220.0)
    pre = preprocess_wav_bytes(sample_wav, settings)
    probs, agg_prob, label = classifier.predict_windows(pre.windows, settings)
    assert len(probs) == len(pre.windows)
    assert 0.0 <= agg_prob <= 1.0
    assert label in {"normal", "pathological"}

    # Verify the winning model was registered in MLflow Model Registry
    client = MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions("name='cardio_pcg_classifier'")
    assert len(versions) >= 1

"""Offline smoke test for the 5-algorithm training benchmark and ONNX export."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
import torch
from mlflow.tracking import MlflowClient

from app.config import Settings
from app.inference import OnnxAudioClassifier
from app.preprocessing import preprocess_wav_bytes
from tests.test_audio import make_synthetic_wav
from training.dataset import build_dataset_splits
from training.models import TransformerCNNHybrid, export_model_to_onnx
from training.train_benchmark import (
    _compute_metrics,
    aggregate_record_predictions,
    main,
    run_benchmark,
)


def test_cli_passes_output_directory_to_benchmark(tmp_path, monkeypatch):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "candidate"
    captured = {}

    monkeypatch.setattr(
        "training.train_benchmark.build_dataset_splits_from_manifest",
        lambda manifest, settings: object(),
    )

    def fake_run_benchmark(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(name="svm_rbf"), []

    monkeypatch.setattr("training.train_benchmark.run_benchmark", fake_run_benchmark)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_benchmark",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
        ],
    )

    main()

    assert captured["output_dir"] == output_dir


def test_transformer_hybrid_onnx_export_roundtrip(tmp_path: Path) -> None:
    model = TransformerCNNHybrid(num_classes=2).eval()
    sample = np.random.default_rng(42).standard_normal((2, 1, 64, 63), dtype=np.float32)
    model_path = tmp_path / "transformer.onnx"

    export_model_to_onnx("transformer_cnn_hybrid", model, sample, model_path)
    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    actual = session.run(["logits"], {"input": sample})[0]
    with torch.inference_mode():
        expected = model(torch.from_numpy(sample)).numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_record_metrics_average_windows_without_record_identifiers() -> None:
    labels = np.asarray([0, 0, 1, 1, 1], dtype=np.int64)
    probabilities = np.asarray([0.1, 0.3, 0.4, 0.8, 0.9], dtype=np.float64)
    record_indices = np.asarray([4, 4, 7, 7, 7], dtype=np.int64)

    record_labels, record_probabilities = aggregate_record_predictions(
        labels,
        probabilities,
        record_indices,
    )

    np.testing.assert_array_equal(record_labels, [0, 1])
    np.testing.assert_allclose(record_probabilities, [0.2, 0.7])


def test_record_aggregation_rejects_mixed_window_labels() -> None:
    with pytest.raises(ValueError, match="same label"):
        aggregate_record_predictions(
            np.asarray([0, 1]),
            np.asarray([0.2, 0.8]),
            np.asarray([3, 3]),
        )


def test_metrics_include_confusion_and_specificity() -> None:
    metrics = _compute_metrics(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.7, 0.4, 0.9]),
        threshold=0.5,
    )

    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 1
    assert metrics["specificity_normal"] == 0.5


def test_metrics_reject_single_class_evaluations() -> None:
    with pytest.raises(ValueError, match="both classes"):
        _compute_metrics(
            np.asarray([1, 1]),
            np.asarray([0.6, 0.8]),
        )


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
    report_path = settings.model_dir / "benchmark_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["evaluation_unit"] == "recording"
    assert report["held_out_test"]["selected_model"] == best.name
    assert report["threshold_sweep"]
    assert (settings.model_dir / "benchmark_report.html").is_file()
    assert (settings.model_dir / "benchmark_report.md").is_file()
    assert (settings.model_dir / "validation_curves.png").is_file()
    assert (settings.model_dir / "threshold_tradeoff.png").is_file()
    assert (settings.model_dir / "held_out_confusion_matrix.png").is_file()
    for report_name in (
        "benchmark_report.json",
        "benchmark_report.md",
        "benchmark_report.html",
    ):
        report_text = (settings.model_dir / report_name).read_text(encoding="utf-8")
        assert "n_0.wav" not in report_text
        assert "a_0.wav" not in report_text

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

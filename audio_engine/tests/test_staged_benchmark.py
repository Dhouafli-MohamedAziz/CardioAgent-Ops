"""Offline tests for the Airflow benchmark stages using synthetic feature arrays."""

import json
from pathlib import Path

import numpy as np

from training.dataset import DatasetSplits
from training.staged_benchmark import (
    MODEL_NAMES,
    finalize_benchmark,
    load_feature_cache,
    prepare_feature_cache,
    save_feature_cache,
    train_candidate,
)
from training.train_benchmark import _compute_metrics


def _synthetic_splits() -> DatasetSplits:
    rng = np.random.default_rng(42)
    y_train = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    y_eval = np.asarray([0, 0, 1, 1], dtype=np.int64)
    return DatasetSplits(
        x_1d_train=rng.normal(size=(8, 4)).astype(np.float32),
        x_1d_val=rng.normal(size=(4, 4)).astype(np.float32),
        x_2d_train=rng.normal(size=(8, 1, 64, 16)).astype(np.float32),
        x_2d_val=rng.normal(size=(4, 1, 64, 16)).astype(np.float32),
        y_train=y_train,
        y_val=y_eval,
        val_record_indices=np.arange(4, dtype=np.int64),
        x_1d_test=rng.normal(size=(4, 4)).astype(np.float32),
        x_2d_test=rng.normal(size=(4, 1, 64, 16)).astype(np.float32),
        y_test=y_eval.copy(),
        test_record_indices=np.arange(4, dtype=np.int64),
    )


def test_staged_feature_cache_training_selection_and_test(
    tmp_path: Path,
    monkeypatch,
) -> None:
    splits = _synthetic_splits()
    monkeypatch.setattr(
        "training.staged_benchmark.build_dataset_splits_from_manifest",
        lambda manifest_path, settings: splits,
    )
    feature_cache = prepare_feature_cache(
        tmp_path / "manifest.json",
        tmp_path / "features.npz",
    )
    restored = load_feature_cache(feature_cache)
    np.testing.assert_array_equal(restored.y_train, splits.y_train)
    assert restored.y_test is None
    held_out = load_feature_cache(feature_cache, include_held_out_test=True)
    np.testing.assert_array_equal(held_out.test_record_indices, splits.test_record_indices)

    tracking_uri = (tmp_path / "mlruns").resolve().as_uri()
    candidate_root = tmp_path / "candidates"
    decision_tree_result = train_candidate(
        feature_cache_path=feature_cache,
        model_name="decision_tree",
        output_dir=candidate_root / "decision_tree",
        tracking_uri=tracking_uri,
        workflow_run_hash="synthetic-run",
        epochs=1,
        use_pretrained=False,
    )
    assert decision_tree_result.is_file()
    assert (decision_tree_result.parent / "model.joblib").is_file()
    custom_cnn_result = train_candidate(
        feature_cache_path=feature_cache,
        model_name="custom_cnn",
        output_dir=candidate_root / "custom_cnn",
        tracking_uri=tracking_uri,
        workflow_run_hash="synthetic-run",
        epochs=1,
        use_pretrained=False,
    )
    assert (custom_cnn_result.parent / "model_state.pt").is_file()

    validation_labels = np.asarray([0, 0, 1, 1], dtype=np.int64)
    decision_tree_probabilities = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    custom_cnn_probabilities = np.asarray([0.1, 0.6, 0.7, 0.8], dtype=np.float64)
    decision_tree_metrics = _compute_metrics(
        validation_labels,
        decision_tree_probabilities,
    )
    custom_cnn_metrics = _compute_metrics(
        validation_labels,
        custom_cnn_probabilities,
    )
    for model_name in MODEL_NAMES:
        model_dir = candidate_root / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        if model_name == "custom_cnn":
            metrics = custom_cnn_metrics
            probabilities = custom_cnn_probabilities
        else:
            metrics = decision_tree_metrics
            probabilities = decision_tree_probabilities
        result = {
            "name": model_name,
            "feature_type": "1d" if model_name == "decision_tree" else "2d",
            "metrics": metrics,
            "window_metrics": metrics,
            "training_losses": [],
            "validation_losses": [],
            "val_latency_ms": 0.0,
            "peak_mem_mb": 0.0,
        }
        (model_dir / "model_result.json").write_text(
            json.dumps(result),
            encoding="utf-8",
        )
        np.savez(
            model_dir / "validation_predictions.npz",
            labels=validation_labels,
            probabilities=probabilities,
        )

    output_dir = candidate_root / "candidate"
    finalize_benchmark(
        feature_cache_path=feature_cache,
        result_paths=[
            candidate_root / name / "model_result.json" for name in MODEL_NAMES
        ],
        output_dir=output_dir,
        tracking_uri=tracking_uri,
        workflow_run_hash="synthetic-run",
        model_file_name="cardio_model.onnx",
        model_meta_file_name="cardio_model_meta.json",
    )

    report = json.loads((output_dir / "benchmark_report.json").read_text())
    assert report["selected_model"] == "custom_cnn"
    assert report["held_out_test"]["selected_model"] == "custom_cnn"
    assert (output_dir / "cardio_model.onnx").is_file()
    assert (output_dir / "benchmark_report.html").is_file()


def test_feature_cache_roundtrip_keeps_optional_test_split_absent(tmp_path: Path) -> None:
    splits = _synthetic_splits()
    splits_without_test = DatasetSplits(
        x_1d_train=splits.x_1d_train,
        x_1d_val=splits.x_1d_val,
        x_2d_train=splits.x_2d_train,
        x_2d_val=splits.x_2d_val,
        y_train=splits.y_train,
        y_val=splits.y_val,
        val_record_indices=splits.val_record_indices,
    )
    cache_path = tmp_path / "features.npz"

    save_feature_cache(splits_without_test, cache_path)

    restored = load_feature_cache(cache_path)
    assert restored.y_test is None
    assert restored.test_record_indices is None
    restored_with_test = load_feature_cache(
        cache_path,
        include_held_out_test=True,
    )
    assert restored_with_test.y_test is None

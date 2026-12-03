"""Staged benchmark commands used by the optional Airflow workflow."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import torch
from mlflow.exceptions import MlflowException
from torch import nn

from app.config import get_settings
from training.dataset import DatasetSplits, build_dataset_splits_from_manifest
from training.models import (
    CustomCNN2D,
    ResNet18Transfer,
    TransformerCNNHybrid,
    build_tabular_models,
    export_model_to_onnx,
)
from training.train_benchmark import (
    ModelResult,
    _compute_metrics,
    _measure_eval,
    _predict_deep_model,
    _register_onnx_model,
    _train_pytorch_model,
    aggregate_record_predictions,
    write_benchmark_report,
)

logger = logging.getLogger("audio_engine.staged_benchmark")

MODEL_NAMES = (
    "decision_tree",
    "svm_rbf",
    "custom_cnn",
    "resnet18_transfer",
    "transformer_cnn_hybrid",
)

_FEATURE_ARRAYS = (
    "x_1d_train",
    "x_1d_val",
    "x_2d_train",
    "x_2d_val",
    "y_train",
    "y_val",
    "val_record_indices",
)

_TEST_ARRAYS = (
    "x_1d_test",
    "x_2d_test",
    "y_test",
    "test_record_indices",
)


def _array_or_empty(value: np.ndarray | None) -> np.ndarray:
    """Represent an absent optional split with an empty numeric array."""
    return value if value is not None else np.empty((0,), dtype=np.float32)


def _optional_array(value: np.ndarray) -> np.ndarray | None:
    return value if value.size else None


def _held_out_cache_path(cache_path: Path) -> Path:
    return cache_path.with_name(f"{cache_path.stem}_held_out{cache_path.suffix}")


def save_feature_cache(splits: DatasetSplits, output_path: Path) -> None:
    """Persist train/validation and held-out test arrays in separate numeric files."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        np.savez(
            handle,
            x_1d_train=splits.x_1d_train,
            x_1d_val=splits.x_1d_val,
            x_2d_train=splits.x_2d_train,
            x_2d_val=splits.x_2d_val,
            y_train=splits.y_train,
            y_val=splits.y_val,
            val_record_indices=splits.val_record_indices,
        )
    with _held_out_cache_path(output_path).open("wb") as handle:
        np.savez(
            handle,
            x_1d_test=_array_or_empty(splits.x_1d_test),
            x_2d_test=_array_or_empty(splits.x_2d_test),
            y_test=_array_or_empty(splits.y_test),
            test_record_indices=_array_or_empty(splits.test_record_indices),
        )


def load_feature_cache(
    cache_path: Path,
    include_held_out_test: bool = False,
) -> DatasetSplits:
    """Load a numeric feature cache without enabling pickle deserialization."""
    with np.load(cache_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in _FEATURE_ARRAYS}
    test_arrays: dict[str, np.ndarray] = {
        name: np.empty((0,), dtype=np.float32) for name in _TEST_ARRAYS
    }
    if include_held_out_test:
        with np.load(_held_out_cache_path(cache_path), allow_pickle=False) as archive:
            test_arrays = {name: archive[name] for name in _TEST_ARRAYS}
    return DatasetSplits(
        x_1d_train=arrays["x_1d_train"],
        x_1d_val=arrays["x_1d_val"],
        x_2d_train=arrays["x_2d_train"],
        x_2d_val=arrays["x_2d_val"],
        y_train=arrays["y_train"],
        y_val=arrays["y_val"],
        val_record_indices=arrays["val_record_indices"],
        x_1d_test=_optional_array(test_arrays["x_1d_test"]),
        x_2d_test=_optional_array(test_arrays["x_2d_test"]),
        y_test=_optional_array(test_arrays["y_test"]),
        test_record_indices=_optional_array(test_arrays["test_record_indices"]),
    )


def prepare_feature_cache(manifest_path: Path, output_path: Path) -> Path:
    """Extract the shared train/validation/test features once for all models."""
    settings = get_settings()
    splits = build_dataset_splits_from_manifest(manifest_path, settings)
    save_feature_cache(splits, output_path)
    logger.info(
        "FEATURE_CACHE_COMPLETE train_windows=%d validation_windows=%d test_windows=%d",
        len(splits.y_train),
        len(splits.y_val),
        len(splits.y_test) if splits.y_test is not None else 0,
    )
    return output_path


def _new_model(
    model_name: str,
    use_pretrained: bool,
    seed: int = 42,
) -> tuple[Any, str]:
    if model_name in {"decision_tree", "svm_rbf"}:
        return build_tabular_models(seed=seed)[model_name], "1d"
    if model_name == "custom_cnn":
        return CustomCNN2D(num_classes=2), "2d"
    if model_name == "resnet18_transfer":
        return ResNet18Transfer(num_classes=2, pretrained=use_pretrained), "2d"
    if model_name == "transformer_cnn_hybrid":
        return TransformerCNNHybrid(num_classes=2), "2d"
    raise ValueError(f"Unsupported benchmark model: {model_name}")


def train_candidate(
    feature_cache_path: Path,
    model_name: str,
    output_dir: Path,
    tracking_uri: str,
    workflow_run_hash: str,
    epochs: int,
    use_pretrained: bool,
    seed: int = 42,
) -> Path:
    """Train and evaluate one candidate, saving its checkpoint and aggregate metrics."""
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unsupported benchmark model: {model_name}")
    if epochs < 1:
        raise ValueError("epochs must be greater than zero")

    settings = get_settings()
    splits = load_feature_cache(feature_cache_path)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, feature_type = _new_model(model_name, use_pretrained, seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = splits.x_1d_train if feature_type == "1d" else splits.x_2d_train
    x_val = splits.x_1d_val if feature_type == "1d" else splits.x_2d_val
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cardioagent-pcg-benchmark")

    with mlflow.start_run(run_name=f"airflow_{model_name}"):
        mlflow.set_tags(
            {
                "workflow": "cardio_pcg_training",
                "workflow_run_hash": workflow_run_hash,
                "stage": "candidate_training",
            }
        )
        mlflow.log_params(
            {
                "model_name": model_name,
                "feature_type": feature_type,
                "epochs": epochs if feature_type == "2d" else 0,
                "seed": seed,
                "device": str(device),
                "n_train_windows": len(splits.y_train),
                "n_validation_windows": len(splits.y_val),
            }
        )

        if feature_type == "1d":
            model.fit(x_train, splits.y_train)
            probabilities, elapsed_ms, peak_mem_mb = _measure_eval(
                lambda: model.predict_proba(x_val)[:, 1]
            )
            training_losses: list[float] = []
            validation_losses: list[float] = []
        else:
            (probabilities, training_losses, validation_losses), elapsed_ms, peak_mem_mb = (
                _measure_eval(
                    lambda: _train_pytorch_model(
                        model=model,
                        model_name=model_name,
                        x_train=x_train,
                        y_train=splits.y_train,
                        x_val=x_val,
                        y_val=splits.y_val,
                        epochs=epochs,
                        batch_size=32,
                        lr=1e-3,
                        device=device,
                    )
                )
            )

        labels, record_probabilities = aggregate_record_predictions(
            splits.y_val,
            probabilities,
            splits.val_record_indices,
        )
        metrics = _compute_metrics(
            labels,
            record_probabilities,
            settings.decision_threshold,
        )
        window_metrics = _compute_metrics(
            splits.y_val,
            probabilities,
            settings.decision_threshold,
        )
        mlflow.log_param("evaluation_unit", "recording")
        mlflow.log_metrics(metrics)
        mlflow.log_metrics({f"window_{key}": value for key, value in window_metrics.items()})
        for epoch, (train_loss, val_loss) in enumerate(
            zip(training_losses, validation_losses, strict=True), start=1
        ):
            mlflow.log_metric("training_loss", train_loss, step=epoch)
            mlflow.log_metric("validation_loss", val_loss, step=epoch)

        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_dir / (
            "model.joblib" if feature_type == "1d" else "model_state.pt"
        )
        if feature_type == "1d":
            joblib.dump(model, checkpoint_path)
        else:
            torch.save(
                {key: value.detach().cpu() for key, value in model.state_dict().items()},
                checkpoint_path,
            )

        predictions_path = output_dir / "validation_predictions.npz"
        np.savez(predictions_path, labels=labels, probabilities=record_probabilities)
        result_path = output_dir / "model_result.json"
        result = {
            "name": model_name,
            "feature_type": feature_type,
            "metrics": metrics,
            "window_metrics": window_metrics,
            "training_losses": training_losses,
            "validation_losses": validation_losses,
            "val_latency_ms": elapsed_ms,
            "peak_mem_mb": peak_mem_mb,
        }
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(result_path))
        logger.info(
            "MODEL_COMPLETE model=%s validation_recall=%.4f "
            "validation_precision=%.4f validation_f1=%.4f",
            model_name,
            metrics["recall_pathological"],
            metrics["precision_pathological"],
            metrics["f1_pathological"],
        )
    return result_path


def _load_candidate_result(result_path: Path) -> ModelResult:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    predictions_path = result_path.parent / "validation_predictions.npz"
    with np.load(predictions_path, allow_pickle=False) as predictions:
        labels = predictions["labels"]
        probabilities = predictions["probabilities"]
    expected_name = result_path.parent.name
    if result.get("name") != expected_name:
        raise ValueError("Candidate result name does not match its staged directory")
    if len(labels) != len(probabilities) or not len(labels):
        raise ValueError("Candidate validation predictions are missing or inconsistent")
    return ModelResult(
        name=result["name"],
        feature_type=result["feature_type"],
        metrics=result["metrics"],
        window_metrics=result["window_metrics"],
        model=None,
        validation_labels=labels,
        validation_probabilities=probabilities,
        training_losses=result["training_losses"],
        validation_losses=result["validation_losses"],
        val_latency_ms=result["val_latency_ms"],
        peak_mem_mb=result["peak_mem_mb"],
    )


def _load_selected_model(
    result_path: Path,
    seed: int,
) -> Any:
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result["feature_type"] == "1d":
        return joblib.load(result_path.parent / "model.joblib")

    model, _ = _new_model(result["name"], use_pretrained=False, seed=seed)
    if not isinstance(model, nn.Module):
        raise TypeError("Deep-learning candidate did not create a PyTorch model")
    state = torch.load(
        result_path.parent / "model_state.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state)
    return model


def finalize_benchmark(
    feature_cache_path: Path,
    result_paths: list[Path],
    output_dir: Path,
    tracking_uri: str,
    workflow_run_hash: str,
    model_file_name: str,
    model_meta_file_name: str,
    seed: int = 42,
) -> Path:
    """Select on validation, evaluate test once, then export and write reports."""
    results_by_name = {
        result.name: result for result in map(_load_candidate_result, result_paths)
    }
    results = [results_by_name[name] for name in MODEL_NAMES if name in results_by_name]
    if {result.name for result in results} != set(MODEL_NAMES) or len(results) != len(
        MODEL_NAMES
    ):
        raise ValueError("Finalization requires exactly one result for each benchmark model")

    settings = get_settings()
    splits = load_feature_cache(feature_cache_path, include_held_out_test=True)
    best = max(
        results,
        key=lambda result: (
            result.metrics["recall_pathological"],
            result.metrics["f1_pathological"],
            result.metrics["roc_auc"],
        ),
    )
    selected_result_path = next(
        path for path in result_paths if path.parent.name == best.name
    )
    best = replace(
        best,
        model=_load_selected_model(selected_result_path, seed),
    )
    logger.info(
        "BENCHMARK_SELECTED model=%s validation_recall=%.4f "
        "validation_precision=%.4f validation_f1=%.4f",
        best.name,
        best.metrics["recall_pathological"],
        best.metrics["precision_pathological"],
        best.metrics["f1_pathological"],
    )

    test_metrics = None
    if splits.y_test is not None:
        if splits.test_record_indices is None:
            raise ValueError("Held-out test features are missing record indices")
        test_features = (
            splits.x_1d_test if best.feature_type == "1d" else splits.x_2d_test
        )
        if test_features is None:
            raise ValueError("Held-out test features are missing for the selected model")
        if best.feature_type == "1d":
            test_window_probabilities = best.model.predict_proba(test_features)[:, 1]
        else:
            test_window_probabilities = _predict_deep_model(
                best.model,
                test_features,
                torch.device("cpu"),
                batch_size=32,
            )
        test_labels, test_probabilities = aggregate_record_predictions(
            splits.y_test,
            test_window_probabilities,
            splits.test_record_indices,
        )
        test_metrics = _compute_metrics(
            test_labels,
            test_probabilities,
            settings.decision_threshold,
        )
        logger.info(
            "HELD_OUT_TEST_COMPLETE model=%s recordings=%d recall=%.4f "
            "precision=%.4f f1=%.4f",
            best.name,
            len(test_labels),
            test_metrics["recall_pathological"],
            test_metrics["precision_pathological"],
            test_metrics["f1_pathological"],
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / model_file_name
    meta_path = output_dir / model_meta_file_name
    sample_input = (
        splits.x_1d_val if best.feature_type == "1d" else splits.x_2d_val
    )
    export_model_to_onnx(best.name, best.model, sample_input, model_path)
    meta_path.write_text(
        json.dumps(
            {
                "name": best.name,
                "version": settings.service_version,
                "feature_type": best.feature_type,
                "threshold": settings.decision_threshold,
                "recall_pathological": best.metrics["recall_pathological"],
                "f1_pathological": best.metrics["f1_pathological"],
                "roc_auc": best.metrics["roc_auc"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    report_paths = write_benchmark_report(
        results,
        best,
        output_dir,
        settings.decision_threshold,
        test_metrics,
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("cardioagent-pcg-benchmark")
    with mlflow.start_run(run_name="airflow_selection_and_export"):
        mlflow.set_tags(
            {
                "workflow": "cardio_pcg_training",
                "workflow_run_hash": workflow_run_hash,
                "stage": "selection_test_export",
            }
        )
        mlflow.log_param("selected_model", best.name)
        mlflow.log_param("evaluation_unit", "recording")
        mlflow.log_metrics(
            {
                f"validation_{key}": value
                for key, value in best.metrics.items()
            }
        )
        if test_metrics is not None:
            mlflow.log_metrics(
                {f"test_{key}": value for key, value in test_metrics.items()}
            )
        for artifact_path in (model_path, meta_path, *report_paths):
            mlflow.log_artifact(str(artifact_path))
        try:
            _register_onnx_model(model_path, "cardio_pcg_classifier")
        except (MlflowException, OSError, RuntimeError) as exc:
            logger.warning("mlflow_model_registration_skipped error=%s", type(exc).__name__)

    logger.info(
        "CANDIDATE_REPORT_COMPLETE model=%s report_files=%d",
        best.name,
        len(report_paths),
    )
    return output_dir


def main() -> None:
    """Run one concrete preparation, model-training, or finalization stage."""
    parser = argparse.ArgumentParser(description="Staged CardioAgent PCG benchmark")
    subparsers = parser.add_subparsers(dest="stage", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--feature-cache", type=Path, required=True)
    train.add_argument("--model-name", choices=MODEL_NAMES, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--tracking-uri", required=True)
    train.add_argument("--workflow-run-hash", required=True)
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--no-pretrained", action="store_true")

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--feature-cache", type=Path, required=True)
    finalize.add_argument("--result", type=Path, action="append", required=True)
    finalize.add_argument("--output-dir", type=Path, required=True)
    finalize.add_argument("--tracking-uri", required=True)
    finalize.add_argument("--workflow-run-hash", required=True)
    finalize.add_argument("--model-file-name", default="cardio_model.onnx")
    finalize.add_argument("--model-meta-file-name", default="cardio_model_meta.json")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.stage == "prepare":
        prepare_feature_cache(args.manifest, args.output)
    elif args.stage == "train":
        train_candidate(
            feature_cache_path=args.feature_cache,
            model_name=args.model_name,
            output_dir=args.output_dir,
            tracking_uri=args.tracking_uri,
            workflow_run_hash=args.workflow_run_hash,
            epochs=args.epochs,
            use_pretrained=not args.no_pretrained,
        )
    else:
        finalize_benchmark(
            feature_cache_path=args.feature_cache,
            result_paths=args.result,
            output_dir=args.output_dir,
            tracking_uri=args.tracking_uri,
            workflow_run_hash=args.workflow_run_hash,
            model_file_name=args.model_file_name,
            model_meta_file_name=args.model_meta_file_name,
        )


if __name__ == "__main__":
    main()

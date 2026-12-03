"""MLflow-tracked 5-algorithm benchmark and ONNX deliverable exporter."""

import argparse
import html
import json
import logging
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import mlflow
import mlflow.onnx
import numpy as np
import onnx
import torch
from mlflow.exceptions import MlflowException
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.config import Settings, get_settings
from training.dataset import (
    DatasetSplits,
    build_dataset_splits,
    build_dataset_splits_from_manifest,
)
from training.models import (
    build_deep_models,
    build_tabular_models,
    export_model_to_onnx,
)

logger = logging.getLogger("audio_engine.benchmark")


@dataclass(frozen=True)
class ModelResult:
    """Privacy-safe validation results and training curves for one model."""

    name: str
    feature_type: Literal["1d", "2d"]
    metrics: dict[str, float]
    window_metrics: dict[str, float]
    model: Any
    validation_labels: np.ndarray
    validation_probabilities: np.ndarray
    training_losses: list[float]
    validation_losses: list[float]
    val_latency_ms: float = 0.0
    peak_mem_mb: float = 0.0


def _compute_metrics(
    y_true: np.ndarray, probs_pos: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    if (
        y_true.ndim != 1
        or probs_pos.ndim != 1
        or len(y_true) == 0
        or len(y_true) != len(probs_pos)
    ):
        raise ValueError("Labels and probabilities must have equal non-zero lengths")
    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Evaluation data must contain both classes")
    if not np.isfinite(probs_pos).all() or np.any((probs_pos < 0) | (probs_pos > 1)):
        raise ValueError("Probabilities must be finite values between 0 and 1")
    if not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be between 0 and 1")

    y_pred = (probs_pos >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    roc = float(roc_auc_score(y_true, probs_pos))
    return {
        "threshold": float(threshold),
        "recall_pathological": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "precision_pathological": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "f1_pathological": float(
            f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "specificity_normal": float(
            recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        ),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": roc,
        "average_precision": float(average_precision_score(y_true, probs_pos)),
        "true_negative": float(tn),
        "false_positive": float(fp),
        "false_negative": float(fn),
        "true_positive": float(tp),
    }


def aggregate_record_predictions(
    labels: np.ndarray,
    probabilities: np.ndarray,
    record_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Average window scores per recording without retaining recording identifiers."""
    if not (len(labels) == len(probabilities) == len(record_indices)) or not len(labels):
        raise ValueError(
            "Labels, probabilities, and record indices must have equal non-zero lengths"
        )
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary values")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("Probabilities must be finite values between 0 and 1")
    unique_indices, inverse = np.unique(record_indices, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(unique_indices))
    positive_counts = np.bincount(
        inverse,
        weights=labels.astype(np.float64),
        minlength=len(unique_indices),
    )
    if np.any((positive_counts != 0) & (positive_counts != counts)):
        raise ValueError("All windows from a recording must have the same label")
    probability_sums = np.bincount(
        inverse,
        weights=probabilities.astype(np.float64),
        minlength=len(unique_indices),
    )
    return (
        (positive_counts > 0).astype(np.int64),
        (probability_sums / counts).astype(np.float64),
    )


def _train_pytorch_model(
    model: nn.Module,
    model_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> tuple[np.ndarray, list[float], list[float]]:
    """Train a PyTorch model and return validation probabilities and loss histories."""
    model.to(device)
    n_pos = max(int(np.sum(y_train == 1)), 1)
    n_neg = max(int(np.sum(y_train == 0)), 1)
    weights = torch.tensor([1.0, n_neg / float(n_pos)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    train_ds = TensorDataset(
        torch.from_numpy(x_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    val_tensor = torch.from_numpy(x_val.astype(np.float32))
    val_labels = torch.from_numpy(y_val.astype(np.int64))
    training_losses: list[float] = []
    validation_losses: list[float] = []
    val_probs = np.empty(0, dtype=np.float32)
    for epoch in range(epochs):
        model.train()
        train_loss_total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_total += float(loss.item()) * len(yb)

        model.eval()
        validation_loss_total = 0.0
        val_probs_by_batch: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(val_tensor), batch_size):
                end = start + batch_size
                xb = val_tensor[start:end].to(device)
                yb = val_labels[start:end].to(device)
                logits = model(xb)
                validation_loss_total += float(criterion(logits, yb).item()) * len(yb)
                val_probs_by_batch.append(
                    torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                )
        training_loss = train_loss_total / len(train_ds)
        validation_loss = validation_loss_total / len(val_tensor)
        training_losses.append(training_loss)
        validation_losses.append(validation_loss)
        val_probs = np.concatenate(val_probs_by_batch, axis=0)
        logger.info(
            "TRAINING_PROGRESS model=%s epoch=%d total_epochs=%d "
            "train_loss=%.5f validation_loss=%.5f",
            model_name,
            epoch + 1,
            epochs,
            training_loss,
            validation_loss,
        )
    return val_probs, training_losses, validation_losses


def _predict_deep_model(
    model: nn.Module,
    features: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Return pathological probabilities for held-out feature windows."""
    model.eval()
    feature_tensor = torch.from_numpy(features.astype(np.float32))
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(feature_tensor), batch_size):
            batch = feature_tensor[start : start + batch_size].to(device)
            probabilities.append(
                torch.softmax(model(batch), dim=1)[:, 1].cpu().numpy()
            )
    return np.concatenate(probabilities, axis=0)


def _measure_eval(fn: Any) -> tuple[Any, float, float]:
    """Run fn() and return (result, elapsed_ms, peak_memory_mb)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        res = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    peak_mb = peak_bytes / (1024.0 * 1024.0)
    if torch.cuda.is_available():
        peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return res, round(elapsed_ms, 2), round(peak_mb, 3)


def write_benchmark_report(
    results: list[ModelResult],
    best: ModelResult,
    output_dir: Path,
    threshold: float,
    test_metrics: dict[str, float] | None,
) -> list[Path]:
    """Write offline reports and aggregate-only plots to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_report.json"
    md_path = output_dir / "benchmark_report.md"
    html_path = output_dir / "benchmark_report.html"

    plots: dict[str, Path] = {}
    metric_names = (
        "precision_pathological",
        "recall_pathological",
        "f1_pathological",
        "roc_auc",
    )
    figure, axis = plt.subplots(figsize=(11, 5))
    x = np.arange(len(results))
    width = 0.18
    for metric_index, metric_name in enumerate(metric_names):
        values = [result.metrics[metric_name] for result in results]
        axis.bar(x + (metric_index - 1.5) * width, values, width, label=metric_name)
    axis.set_xticks(x, [result.name.replace("_", " ") for result in results], rotation=15)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Validation score (recording level)")
    axis.set_title("Model comparison at the configured threshold")
    axis.legend(ncols=2)
    figure.tight_layout()
    plots["model_comparison"] = output_dir / "model_comparison.png"
    figure.savefig(plots["model_comparison"], dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for result in results:
        precision, recall, _ = precision_recall_curve(
            result.validation_labels,
            result.validation_probabilities,
        )
        false_positive_rate, true_positive_rate, _ = roc_curve(
            result.validation_labels,
            result.validation_probabilities,
        )
        axes[0].plot(recall, precision, label=result.name.replace("_", " "))
        axes[1].plot(
            false_positive_rate,
            true_positive_rate,
            label=result.name.replace("_", " "),
        )
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="0.6")
    axes[1].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    plots["validation_curves"] = output_dir / "validation_curves.png"
    figure.savefig(plots["validation_curves"], dpi=150)
    plt.close(figure)

    threshold_values = np.linspace(0.05, 0.95, 19)
    threshold_sweep = [
        {
            "threshold": float(value),
            **_compute_metrics(
                best.validation_labels,
                best.validation_probabilities,
                float(value),
            ),
        }
        for value in threshold_values
    ]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for metric_name, label in (
        ("precision_pathological", "Precision"),
        ("recall_pathological", "Recall"),
        ("f1_pathological", "F1"),
        ("specificity_normal", "Specificity"),
    ):
        axis.plot(
            [row["threshold"] for row in threshold_sweep],
            [row[metric_name] for row in threshold_sweep],
            label=label,
        )
    axis.axvline(threshold, linestyle="--", color="0.35", label="Current threshold")
    axis.set(xlabel="Decision threshold", ylabel="Validation score", ylim=(0, 1))
    axis.set_title(f"Threshold trade-off: {best.name.replace('_', ' ')}")
    axis.legend(ncols=2)
    figure.tight_layout()
    plots["threshold_tradeoff"] = output_dir / "threshold_tradeoff.png"
    figure.savefig(plots["threshold_tradeoff"], dpi=150)
    plt.close(figure)

    deep_results = [result for result in results if result.training_losses]
    if deep_results:
        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        for result in deep_results:
            epochs = np.arange(1, len(result.training_losses) + 1)
            label = result.name.replace("_", " ")
            axes[0].plot(epochs, result.training_losses, marker=".", label=label)
            axes[1].plot(epochs, result.validation_losses, marker=".", label=label)
        axes[0].set(xlabel="Epoch", ylabel="Weighted cross-entropy", title="Training loss")
        axes[1].set(xlabel="Epoch", ylabel="Weighted cross-entropy", title="Validation loss")
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)
        figure.tight_layout()
        plots["loss_curves"] = output_dir / "loss_curves.png"
        figure.savefig(plots["loss_curves"], dpi=150)
        plt.close(figure)

    if test_metrics is not None:
        confusion = np.array(
            [
                [test_metrics["true_negative"], test_metrics["false_positive"]],
                [test_metrics["false_negative"], test_metrics["true_positive"]],
            ],
            dtype=np.int64,
        )
        figure, axis = plt.subplots(figsize=(5, 4.5))
        image = axis.imshow(confusion, cmap="Blues")
        axis.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Normal", "Pathological"],
            yticklabels=["Normal", "Pathological"],
            xlabel="Predicted label",
            ylabel="Reference label",
            title=f"Held-out test: {best.name.replace('_', ' ')}",
        )
        for (row, column), value in np.ndenumerate(confusion):
            axis.text(column, row, str(value), ha="center", va="center")
        figure.colorbar(image, ax=axis, label="Recordings")
        figure.tight_layout()
        plots["held_out_confusion_matrix"] = output_dir / "held_out_confusion_matrix.png"
        figure.savefig(plots["held_out_confusion_matrix"], dpi=150)
        plt.close(figure)

    payload = {
        "selected_model": best.name,
        "selection_policy": (
            "Highest validation recording-level pathological recall at the configured "
            "threshold; ties use F1 then ROC-AUC. This is a screening candidate, not "
            "a clinical operating-point recommendation."
        ),
        "evaluation_unit": "recording",
        "decision_threshold": threshold,
        "validation_recordings": len(best.validation_labels),
        "highest_precision_model": max(
            results, key=lambda result: result.metrics["precision_pathological"]
        ).name,
        "highest_f1_model": max(
            results, key=lambda result: result.metrics["f1_pathological"]
        ).name,
        "models": [
            {
                "name": r.name,
                "feature_type": r.feature_type,
                "validation_recording_metrics": r.metrics,
                "validation_window_metrics": r.window_metrics,
                "training_loss": r.training_losses,
                "validation_loss": r.validation_losses,
                "val_latency_ms": round(r.val_latency_ms, 2),
                "peak_mem_mb": round(r.peak_mem_mb, 3),
            }
            for r in results
        ],
        "threshold_sweep": threshold_sweep,
        "held_out_test": (
            {"selected_model": best.name, "metrics": test_metrics}
            if test_metrics is not None
            else None
        ),
        "plots": {name: path.name for name, path in plots.items()},
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# CardioAgent-Ops PCG Benchmark Report",
        "",
        (
            "Metrics are aggregated per recording. The validation set is used to "
            "compare models; the held-out test set is not used to select the model or threshold."
        ),
        "",
        "| Model | Precision | Recall | F1 | Specificity | ROC-AUC | Avg precision |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        metrics = r.metrics
        lines.append(
            f"| {r.name} | {metrics['precision_pathological']:.3f} | "
            f"{metrics['recall_pathological']:.3f} | {metrics['f1_pathological']:.3f} | "
            f"{metrics['specificity_normal']:.3f} | {metrics['roc_auc']:.3f} | "
            f"{metrics['average_precision']:.3f} |"
        )
    lines.extend(["", "## Held-out test"])
    if test_metrics is None:
        lines.append("No held-out test split was supplied; no test score is reported.")
    else:
        lines.append(
            f"Selected on validation only: **{best.name}**; recording-level test "
            f"precision={test_metrics['precision_pathological']:.3f}, "
            f"recall={test_metrics['recall_pathological']:.3f}, "
            f"F1={test_metrics['f1_pathological']:.3f}."
        )
    lines.extend(["", "## Threshold trade-off"])
    lines.append("| Threshold | Precision | Recall | F1 | Specificity |")
    lines.append("|---:|---:|---:|---:|---:|")
    for row in threshold_sweep:
        lines.append(
            f"| {row['threshold']:.2f} | {row['precision_pathological']:.3f} | "
            f"{row['recall_pathological']:.3f} | {row['f1_pathological']:.3f} | "
            f"{row['specificity_normal']:.3f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    chart_sections = "\n".join(
        f'<figure><img src="{html.escape(path.name)}" alt="{html.escape(name.replace("_", " "))}">'
        f"<figcaption>{html.escape(name.replace('_', ' ').title())}</figcaption></figure>"
        for name, path in plots.items()
    )
    html_rows = "\n".join(
        "<tr>"
        f"<th scope=\"row\">{html.escape(result.name.replace('_', ' '))}</th>"
        f"<td>{result.metrics['precision_pathological']:.3f}</td>"
        f"<td>{result.metrics['recall_pathological']:.3f}</td>"
        f"<td>{result.metrics['f1_pathological']:.3f}</td>"
        f"<td>{result.metrics['specificity_normal']:.3f}</td>"
        f"<td>{result.metrics['roc_auc']:.3f}</td>"
        "</tr>"
        for result in results
    )
    test_section = (
        "<p>No held-out test split was supplied.</p>"
        if test_metrics is None
        else (
            f"<p>Selected on validation only: {html.escape(best.name.replace('_', ' '))}; "
            f"held-out precision {test_metrics['precision_pathological']:.3f}, "
            f"recall {test_metrics['recall_pathological']:.3f}, "
            f"F1 {test_metrics['f1_pathological']:.3f}.</p>"
        )
    )
    html_path.write_text(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>PCG Benchmark Report</title><style>"
        "body{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;"
        "padding:0 1rem;color:#172b3a;background:#edf2f4}h1,h2{color:#102b3c}"
        "table{border-collapse:collapse;width:100%;background:#fff}th,td{padding:.65rem;"
        "border-bottom:1px solid #cbd6dc;text-align:left}figure{margin:1rem 0;background:#fff;"
        "padding:1rem;border-radius:.5rem}img{display:block;width:100%;height:auto}"
        "figcaption{color:#425b68;margin-top:.5rem}</style><body>"
        "<h1>PCG benchmark</h1><p>Recording-level validation comparison. "
        "Scores are not a diagnosis. The held-out test split was not used for model "
        "or threshold selection.</p><h2>Validation comparison</h2>"
        "<table><thead><tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th>"
        "<th>Specificity</th><th>ROC-AUC</th></tr></thead>"
        f"<tbody>{html_rows}</tbody></table><h2>Held-out test</h2>{test_section}"
        f"<h2>Charts</h2>{chart_sections}</body></html>",
        encoding="utf-8",
    )
    return [json_path, md_path, html_path, *plots.values()]


def _register_onnx_model(
    model_path: Path,
    registered_model_name: str,
) -> None:
    """Log the ONNX model as an MLflow model and register a version in the Model Registry."""
    onnx_model = onnx.load(str(model_path))
    mlflow.onnx.log_model(
        onnx_model=onnx_model,
        artifact_path="model",
        registered_model_name=registered_model_name,
    )


def run_benchmark(
    splits: DatasetSplits,
    settings: Settings,
    tracking_uri: str | None = None,
    experiment_name: str = "cardioagent-pcg-benchmark",
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    use_pretrained: bool = True,
    output_dir: Path | None = None,
    registered_model_name: str | None = "cardio_pcg_classifier",
    export_best: bool = True,
) -> tuple[ModelResult, list[ModelResult]]:
    """Train five algorithms and evaluate without using the held-out test for selection."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mlflow.set_tracking_uri(tracking_uri or settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    results: list[ModelResult] = []
    target_dir = output_dir or settings.model_dir
    model_path = target_dir / settings.model_file_name
    meta_path = target_dir / settings.model_meta_file_name

    with mlflow.start_run(run_name="pcg_5_model_benchmark"):
        mlflow.log_params(
            {
                "target_sample_rate": settings.target_sample_rate,
                "window_duration_s": settings.window_duration_s,
                "n_train_windows": len(splits.y_train),
                "n_val_windows": len(splits.y_val),
                "n_validation_recordings": len(np.unique(splits.val_record_indices)),
                "n_test_windows": len(splits.y_test) if splits.y_test is not None else 0,
                "n_test_recordings": (
                    len(np.unique(splits.test_record_indices))
                    if splits.test_record_indices is not None
                    else 0
                ),
                "epochs": epochs,
                "device": str(device),
            }
        )

        # 1 & 2: Tabular models on 1D features
        for name, model in build_tabular_models(seed=seed).items():
            with mlflow.start_run(run_name=name, nested=True):
                model.fit(splits.x_1d_train, splits.y_train)
                probs, val_ms, peak_mb = _measure_eval(
                    lambda m=model: m.predict_proba(splits.x_1d_val)[:, 1]
                )
                val_labels, val_record_probs = aggregate_record_predictions(
                    splits.y_val,
                    probs,
                    splits.val_record_indices,
                )
                metrics = _compute_metrics(
                    val_labels,
                    val_record_probs,
                    settings.decision_threshold,
                )
                window_metrics = _compute_metrics(
                    splits.y_val,
                    probs,
                    settings.decision_threshold,
                )
                mlflow.log_param("feature_type", "1d")
                mlflow.log_metrics(metrics)
                mlflow.log_metrics(
                    {f"window_{key}": value for key, value in window_metrics.items()}
                )
                results.append(
                    ModelResult(
                        name=name,
                        feature_type="1d",
                        metrics=metrics,
                        window_metrics=window_metrics,
                        model=model,
                        validation_labels=val_labels,
                        validation_probabilities=val_record_probs,
                        training_losses=[],
                        validation_losses=[],
                        val_latency_ms=val_ms,
                        peak_mem_mb=peak_mb,
                    )
                )
                logger.info(
                    "MODEL_COMPLETE model=%s validation_recall=%.4f "
                    "validation_precision=%.4f validation_f1=%.4f",
                    name,
                    metrics["recall_pathological"],
                    metrics["precision_pathological"],
                    metrics["f1_pathological"],
                )

        # 3, 4 & 5: Deep models on 2D Mel spectrograms
        for name, model in build_deep_models(use_pretrained=use_pretrained).items():
            with mlflow.start_run(run_name=name, nested=True):
                (probs, training_losses, validation_losses), val_ms, peak_mb = _measure_eval(
                    lambda m=model, model_name=name: _train_pytorch_model(
                        model=m,
                        model_name=model_name,
                        x_train=splits.x_2d_train,
                        y_train=splits.y_train,
                        x_val=splits.x_2d_val,
                        y_val=splits.y_val,
                        epochs=epochs,
                        batch_size=batch_size,
                        lr=lr,
                        device=device,
                    )
                )
                val_labels, val_record_probs = aggregate_record_predictions(
                    splits.y_val,
                    probs,
                    splits.val_record_indices,
                )
                metrics = _compute_metrics(
                    val_labels,
                    val_record_probs,
                    settings.decision_threshold,
                )
                window_metrics = _compute_metrics(
                    splits.y_val,
                    probs,
                    settings.decision_threshold,
                )
                mlflow.log_param("feature_type", "2d")
                mlflow.log_param("epochs", epochs)
                mlflow.log_metrics(metrics)
                mlflow.log_metrics(
                    {f"window_{key}": value for key, value in window_metrics.items()}
                )
                results.append(
                    ModelResult(
                        name=name,
                        feature_type="2d",
                        metrics=metrics,
                        window_metrics=window_metrics,
                        model=model,
                        validation_labels=val_labels,
                        validation_probabilities=val_record_probs,
                        training_losses=training_losses,
                        validation_losses=validation_losses,
                        val_latency_ms=val_ms,
                        peak_mem_mb=peak_mb,
                    )
                )
                logger.info(
                    "MODEL_COMPLETE model=%s validation_recall=%.4f "
                    "validation_precision=%.4f validation_f1=%.4f",
                    name,
                    metrics["recall_pathological"],
                    metrics["precision_pathological"],
                    metrics["f1_pathological"],
                )

        best = max(
            results,
            key=lambda result: (
                result.metrics["recall_pathological"],
                result.metrics["f1_pathological"],
                result.metrics["roc_auc"],
            ),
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
                test_window_probs = best.model.predict_proba(test_features)[:, 1]
            else:
                test_window_probs = _predict_deep_model(
                    best.model,
                    test_features,
                    device,
                    batch_size,
                )
            test_labels, test_record_probs = aggregate_record_predictions(
                splits.y_test,
                test_window_probs,
                splits.test_record_indices,
            )
            test_metrics = _compute_metrics(
                test_labels,
                test_record_probs,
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
            mlflow.log_metrics(
                {f"test_{key}": value for key, value in test_metrics.items()}
            )

        if export_best:
            sample_in = (
                splits.x_1d_val if best.feature_type == "1d" else splits.x_2d_val
            )
            export_model_to_onnx(best.name, best.model, sample_in, model_path)

            meta_payload = {
                "name": best.name,
                "version": settings.service_version,
                "feature_type": best.feature_type,
                "threshold": settings.decision_threshold,
                "recall_pathological": best.metrics["recall_pathological"],
                "f1_pathological": best.metrics["f1_pathological"],
                "roc_auc": best.metrics["roc_auc"],
            }
            meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

            report_paths = write_benchmark_report(
                results,
                best,
                target_dir,
                settings.decision_threshold,
                test_metrics,
            )
            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(meta_path))
            for report_path in report_paths:
                mlflow.log_artifact(str(report_path))
            if registered_model_name:
                try:
                    _register_onnx_model(model_path, registered_model_name)
                    mlflow.log_param("registered_model_name", registered_model_name)
                except (MlflowException, OSError, RuntimeError) as exc:
                    logger.warning("mlflow_model_registration_skipped error=%s", exc)

        mlflow.log_param("selected_model", best.name)
        mlflow.log_metric(
            "best_recall_pathological",
            best.metrics["recall_pathological"],
        )

    return best, results


def main() -> None:
    """CLI entry point to run the 5-model benchmark on a PCG dataset directory."""
    parser = argparse.ArgumentParser(description="CardioAgent-Ops 5-Model Audio Benchmark")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--data-dir", type=Path, help="Path to train directory")
    source_group.add_argument(
        "--manifest",
        type=Path,
        help="Path to a data-engineering manifest with train/val splits",
    )
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI override")
    parser.add_argument("--epochs", type=int, default=8, help="Epochs for deep learning models")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for model and reports (defaults to the configured model directory)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional cap per class (directory mode only)",
    )
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ResNet pretrained weights")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    if args.manifest is not None:
        splits = build_dataset_splits_from_manifest(args.manifest, settings)
    else:
        splits = build_dataset_splits(
            data_dir=args.data_dir,
            settings=settings,
            max_files_per_class=args.max_files,
        )
    best, all_results = run_benchmark(
        splits=splits,
        settings=settings,
        tracking_uri=args.tracking_uri,
        epochs=args.epochs,
        use_pretrained=not args.no_pretrained,
        output_dir=args.output_dir,
    )
    for res in all_results:
        metrics = res.metrics
        print(
            f"{res.name:24s} | precision={metrics['precision_pathological']:.4f} "
            f"recall={metrics['recall_pathological']:.4f} "
            f"f1={metrics['f1_pathological']:.4f} "
            f"auc={metrics['roc_auc']:.4f}"
        )
    print(f"Selected validation candidate (max pathological recall): {best.name}")


if __name__ == "__main__":
    main()

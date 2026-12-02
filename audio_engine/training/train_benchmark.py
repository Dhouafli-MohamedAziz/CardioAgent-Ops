"""MLflow-tracked 5-algorithm benchmark and ONNX deliverable exporter."""

import argparse
import json
import logging
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mlflow
import mlflow.onnx
import numpy as np
import onnx
import torch
from mlflow.exceptions import MlflowException
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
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
    """Evaluation summary for a single benchmarked model."""

    name: str
    feature_type: Literal["1d", "2d"]
    recall_pathological: float
    precision_pathological: float
    f1_pathological: float
    accuracy: float
    roc_auc: float
    model: Any
    val_latency_ms: float = 0.0
    peak_mem_mb: float = 0.0


def _compute_metrics(
    y_true: np.ndarray, probs_pos: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = (probs_pos >= threshold).astype(np.int64)
    roc = (
        float(roc_auc_score(y_true, probs_pos))
        if len(np.unique(y_true)) > 1
        else 0.5
    )
    return {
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
        "roc_auc": roc,
    }


def _train_pytorch_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> np.ndarray:
    """Train a PyTorch 2D/hybrid classifier with class-balanced loss and return val probs."""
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

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    val_probs: list[np.ndarray] = []
    val_tensor = torch.from_numpy(x_val.astype(np.float32))
    with torch.no_grad():
        for start in range(0, len(val_tensor), batch_size):
            xb = val_tensor[start : start + batch_size].to(device)
            probs = torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy()
            val_probs.append(probs)
    return np.concatenate(val_probs, axis=0)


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
) -> tuple[Path, Path]:
    """Write JSON and Markdown 5-model comparison reports to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_report.json"
    md_path = output_dir / "benchmark_report.md"

    payload = {
        "selected_model": best.name,
        "models": [
            {
                "name": r.name,
                "feature_type": r.feature_type,
                "recall_pathological": round(r.recall_pathological, 4),
                "precision_pathological": round(r.precision_pathological, 4),
                "f1_pathological": round(r.f1_pathological, 4),
                "accuracy": round(r.accuracy, 4),
                "roc_auc": round(r.roc_auc, 4),
                "val_latency_ms": round(r.val_latency_ms, 2),
                "peak_mem_mb": round(r.peak_mem_mb, 3),
            }
            for r in results
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# CardioAgent-Ops 5-Model Audio Benchmark Report",
        "",
        f"Selected model (highest pathological Recall): **{best.name}**",
        "",
        "| Model | Features | Recall | Precision | F1 | Accuracy | ROC-AUC | Val Latency (ms) | Peak Mem (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        mark = " *" if r.name == best.name else ""
        lines.append(
            f"| {r.name}{mark} | {r.feature_type} | {r.recall_pathological:.4f} | "
            f"{r.precision_pathological:.4f} | {r.f1_pathological:.4f} | {r.accuracy:.4f} | "
            f"{r.roc_auc:.4f} | {r.val_latency_ms:.2f} | {r.peak_mem_mb:.3f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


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
) -> tuple[ModelResult, list[ModelResult]]:
    """Train and compare all 5 algorithms under MLflow, exporting the highest-Recall ONNX model."""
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
                metrics = _compute_metrics(splits.y_val, probs, settings.decision_threshold)
                metrics["val_latency_ms"] = val_ms
                metrics["peak_mem_mb"] = peak_mb
                mlflow.log_param("feature_type", "1d")
                mlflow.log_metrics(metrics)
                results.append(
                    ModelResult(
                        name=name,
                        feature_type="1d",
                        model=model,
                        **metrics,
                    )
                )

        # 3, 4 & 5: Deep models on 2D Mel spectrograms
        for name, model in build_deep_models(use_pretrained=use_pretrained).items():
            with mlflow.start_run(run_name=name, nested=True):
                probs, val_ms, peak_mb = _measure_eval(
                    lambda m=model: _train_pytorch_model(
                        model=m,
                        x_train=splits.x_2d_train,
                        y_train=splits.y_train,
                        x_val=splits.x_2d_val,
                        epochs=epochs,
                        batch_size=batch_size,
                        lr=lr,
                        device=device,
                    )
                )
                metrics = _compute_metrics(splits.y_val, probs, settings.decision_threshold)
                metrics["val_latency_ms"] = val_ms
                metrics["peak_mem_mb"] = peak_mb
                mlflow.log_param("feature_type", "2d")
                mlflow.log_param("epochs", epochs)
                mlflow.log_metrics(metrics)
                results.append(
                    ModelResult(
                        name=name,
                        feature_type="2d",
                        model=model,
                        **metrics,
                    )
                )

        best = max(
            results,
            key=lambda r: (r.recall_pathological, r.f1_pathological, r.roc_auc),
        )
        sample_in = (
            splits.x_1d_val if best.feature_type == "1d" else splits.x_2d_val
        )
        export_model_to_onnx(best.name, best.model, sample_in, model_path)

        meta_payload = {
            "name": best.name,
            "version": settings.service_version,
            "feature_type": best.feature_type,
            "threshold": settings.decision_threshold,
            "recall_pathological": best.recall_pathological,
            "f1_pathological": best.f1_pathological,
            "roc_auc": best.roc_auc,
        }
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        mlflow.log_param("selected_model", best.name)
        mlflow.log_metric("best_recall_pathological", best.recall_pathological)
        report_json, report_md = write_benchmark_report(results, best, target_dir)
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(meta_path))
        mlflow.log_artifact(str(report_json))
        mlflow.log_artifact(str(report_md))
        if registered_model_name:
            try:
                _register_onnx_model(model_path, registered_model_name)
                mlflow.log_param("registered_model_name", registered_model_name)
            except (MlflowException, OSError, RuntimeError) as exc:
                logger.warning("mlflow_model_registration_skipped error=%s", exc)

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
    )
    for res in all_results:
        print(
            f"{res.name:24s} | recall={res.recall_pathological:.4f} "
            f"f1={res.f1_pathological:.4f} auc={res.roc_auc:.4f}"
        )
    print(f"Selected best model (max pathological recall): {best.name}")


if __name__ == "__main__":
    main()

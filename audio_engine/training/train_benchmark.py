"""MLflow-tracked 5-algorithm benchmark and ONNX deliverable exporter."""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mlflow
import numpy as np
import torch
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
                probs = model.predict_proba(splits.x_1d_val)[:, 1]
                metrics = _compute_metrics(splits.y_val, probs, settings.decision_threshold)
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
                probs = _train_pytorch_model(
                    model=model,
                    x_train=splits.x_2d_train,
                    y_train=splits.y_train,
                    x_val=splits.x_2d_val,
                    epochs=epochs,
                    batch_size=batch_size,
                    lr=lr,
                    device=device,
                )
                metrics = _compute_metrics(splits.y_val, probs, settings.decision_threshold)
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
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(meta_path))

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

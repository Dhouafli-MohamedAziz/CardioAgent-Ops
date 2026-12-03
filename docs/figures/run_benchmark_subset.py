"""Run a small 5-model benchmark and save report-ready metrics as JSON.

This is a reporting helper, not the production training entry point. It uses a
temporary model directory and a temporary MLflow file store so it never
overwrites the committed ``cardio_model.onnx``.

Usage (from the repository root, with the audio_engine environment):

    python docs/figures/run_benchmark_subset.py --max-files 40 --epochs 1
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIO_ENGINE_ROOT = REPO_ROOT / "audio_engine"
if str(AUDIO_ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(AUDIO_ENGINE_ROOT))

from app.config import Settings
from training.dataset import build_dataset_splits
from training.train_benchmark import run_benchmark


def main() -> None:
    """Run the subset benchmark and write ``benchmark_results.json``."""
    parser = argparse.ArgumentParser(description="CardioAgent-Ops report benchmark")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "ourdataset" / "ourdataset" / "train",
    )
    parser.add_argument("--max-files", type=int, default=40, help="Files per class")
    parser.add_argument("--epochs", type=int, default=1, help="Epochs for deep models")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "benchmark_results.json",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cardio_report_bench_") as temp_dir:
        temp_root = Path(temp_dir)
        settings = Settings(model_dir=temp_root / "models")
        splits = build_dataset_splits(
            data_dir=args.data_dir,
            settings=settings,
            max_files_per_class=args.max_files,
        )
        best, results = run_benchmark(
            splits=splits,
            settings=settings,
            tracking_uri=(temp_root / "mlruns").resolve().as_uri(),
            experiment_name="report-subset-benchmark",
            epochs=args.epochs,
            use_pretrained=False,
            output_dir=settings.model_dir,
            export_best=False,
        )

    payload = {
        "dataset": str(args.data_dir),
        "max_files_per_class": args.max_files,
        "epochs": args.epochs,
        "use_pretrained": False,
        "n_train_windows": len(splits.y_train),
        "n_val_windows": len(splits.y_val),
        "selected_model": best.name,
        "results": [
            {
                "name": result.name,
                "feature_type": result.feature_type,
                "recall_pathological": result.recall_pathological,
                "precision_pathological": result.precision_pathological,
                "f1_pathological": result.f1_pathological,
                "accuracy": result.accuracy,
                "roc_auc": result.roc_auc,
            }
            for result in results
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Wrote {args.output}")
    for result in results:
        print(
            f"{result.name:24s} recall={result.recall_pathological:.4f} "
            f"f1={result.f1_pathological:.4f} auc={result.roc_auc:.4f}"
        )
    print(f"Selected best model (max pathological recall): {best.name}")


if __name__ == "__main__":
    main()

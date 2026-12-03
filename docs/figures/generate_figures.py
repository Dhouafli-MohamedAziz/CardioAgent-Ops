"""Generate report-ready figures for CardioAgent-Ops.

The script reads the real artifacts produced by the project (manifest, committed
ONNX model, subset benchmark JSON, RAG evaluation JSON, QLoRA MLflow metrics)
and writes PNG + PDF figures under ``docs/figures``.

Usage (from the repository root, with the audio_engine environment):

    python docs/figures/generate_figures.py
    python docs/figures/generate_figures.py --max-recordings 160
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIO_ENGINE_ROOT = REPO_ROOT / "audio_engine"
if str(AUDIO_ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(AUDIO_ENGINE_ROOT))

from app.config import Settings
from app.inference import OnnxAudioClassifier
from app.preprocessing import preprocess_wav_bytes
from training.dataset import discover_wav_files

FIG_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data" / "ourdataset" / "ourdataset" / "train"
MANIFEST_PATH = REPO_ROOT / "data" / "processed" / "manifest.json"
MODEL_PATH = AUDIO_ENGINE_ROOT / "models" / "cardio_model.onnx"
META_PATH = AUDIO_ENGINE_ROOT / "models" / "cardio_model_meta.json"
BENCHMARK_PATH = FIG_DIR / "benchmark_results.json"
RAG_EVAL_PATH = FIG_DIR / "rag_eval_results.json"
MLRUNS_DIR = REPO_ROOT / "llm_finetuning" / "mlruns"

COLORS = {
    "blue": "#DCE9F8",
    "green": "#DDF3E4",
    "amber": "#FCEFD5",
    "rose": "#F8DDE2",
    "violet": "#EAE0F6",
    "slate": "#E7ECF2",
    "edge": "#334155",
    "text": "#1F2937",
    "arrow": "#475569",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    }
)


@dataclass
class Node:
    """A labelled box in a flow diagram."""

    key: str
    x: float
    y: float
    w: float
    h: float
    text: str
    color: str = COLORS["blue"]


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing input: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, name: str, formats: list[str]) -> None:
    for fmt in formats:
        output = FIG_DIR / f"{name}.{fmt}"
        fig.savefig(output, dpi=200 if fmt == "png" else None)
        print(f"  wrote {output.name}")
    plt.close(fig)


def _edge_point(node: Node, other: Node) -> tuple[float, float]:
    """Return the point on ``node``'s boundary facing ``other``."""
    dx = other.x - node.x
    dy = other.y - node.y
    if dx == 0 and dy == 0:
        return node.x, node.y
    tx = (node.w / 2) / abs(dx) if dx else float("inf")
    ty = (node.h / 2) / abs(dy) if dy else float("inf")
    t = min(tx, ty) * 1.02
    return node.x + dx * t, node.y + dy * t


def _draw_node(ax: plt.Axes, node: Node) -> None:
    box = FancyBboxPatch(
        (node.x - node.w / 2, node.y - node.h / 2),
        node.w,
        node.h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=1.2,
        edgecolor=COLORS["edge"],
        facecolor=node.color,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        node.x,
        node.y,
        node.text,
        ha="center",
        va="center",
        fontsize=8.6,
        color=COLORS["text"],
        zorder=4,
        linespacing=1.25,
    )


def _draw_edge(
    ax: plt.Axes,
    source: Node,
    target: Node,
    label: str | None = None,
    rad: float = 0.0,
    dashed: bool = False,
) -> None:
    start = _edge_point(source, target)
    end = _edge_point(target, source)
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.4,
        linestyle="--" if dashed else "-",
        color=COLORS["arrow"],
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arrow)
    if label:
        ax.text(
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2,
            label,
            ha="center",
            va="center",
            fontsize=7.5,
            color=COLORS["text"],
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.9},
            zorder=6,
        )


def _new_flow(title: str, xlim: tuple[float, float], ylim: tuple[float, float]) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.set_title(title, fontsize=16, weight="bold", pad=14)
    return fig, ax


def generate_architecture(formats: list[str]) -> None:
    """Six-microservice architecture with request and data flows."""
    fig, ax = _new_flow("CardioAgent-Ops: six-service architecture", (0, 15), (0, 10))

    network = FancyBboxPatch(
        (2.6, 0.8),
        7.8,
        8.5,
        boxstyle="round,pad=0.08,rounding_size=0.20",
        linewidth=1.2,
        edgecolor="#94A3B8",
        facecolor="#F8FAFC",
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(network)
    ax.text(2.9, 9.05, "docker-network", fontsize=9, color="#64748B", style="italic")

    client = Node("client", 1.2, 5.0, 1.9, 1.0, "Client / clinician\nweb dashboard or curl", COLORS["slate"])
    gateway = Node("gateway", 4.1, 7.4, 2.2, 1.1, "api-gateway :8000\nWAV + prompt guardrails\nSSE proxy", COLORS["blue"])
    orchestrator = Node(
        "orchestrator",
        4.2,
        3.9,
        2.8,
        1.5,
        "agent-orchestrator :8001\nLangGraph 3 agents\nPydantic + output guardrails",
        COLORS["violet"],
    )
    audio = Node("audio", 8.6, 8.0, 2.5, 1.2, "audio-engine :8002\nONNX Runtime\n2000 Hz / MFCC / Mel", COLORS["green"])
    vector = Node(
        "vector",
        8.6,
        5.9,
        2.5,
        1.2,
        "vector-db :6333\nQdrant + FastEmbed\nparent retrieval + rerank",
        COLORS["amber"],
    )
    llm = Node("llm", 8.6, 3.8, 2.5, 1.2, "llm-server :11434\nOpenAI-compatible\nQLoRA / GGUF (Ollama)", COLORS["rose"])
    mlflow = Node(
        "mlflow",
        8.6,
        1.6,
        2.5,
        1.1,
        "mlflow-server :5000\ntracking + registry\ninference telemetry",
        COLORS["slate"],
    )
    data = Node("data", 13.0, 7.4, 2.2, 1.1, "ESC PDFs +\nclinical guidelines", COLORS["amber"])
    training = Node("training", 13.0, 2.7, 2.2, 1.2, "Training artifacts\ncardio_model.onnx\nQLoRA adapter", COLORS["green"])

    for node in (client, gateway, orchestrator, audio, vector, llm, mlflow, data, training):
        _draw_node(ax, node)

    _draw_edge(ax, client, gateway, "HTTP")
    _draw_edge(ax, gateway, orchestrator, "POST /orchestrate")
    _draw_edge(ax, orchestrator, audio, "predict", rad=0.05)
    _draw_edge(ax, orchestrator, vector, "search", rad=0.05)
    _draw_edge(ax, orchestrator, llm, "chat", rad=0.05)
    _draw_edge(ax, audio, mlflow, "metrics", rad=-0.12, dashed=True)
    _draw_edge(ax, orchestrator, mlflow, "telemetry", rad=0.10, dashed=True)
    _draw_edge(ax, data, vector, "index", rad=-0.15)
    _draw_edge(ax, training, audio, "model", rad=0.10)
    _draw_edge(ax, training, llm, "adapter", rad=-0.10)

    _save(fig, "01_architecture", formats)


def generate_data_training_pipeline(formats: list[str]) -> None:
    """Data engineering and five-model training pipeline."""
    fig, ax = _new_flow("Data engineering -> five-model benchmark -> ONNX serving", (0, 15), (0, 8))

    pascal = Node("pascal", 1.3, 5.4, 2.1, 1.2, "PASCAL + PhysioNet\nraw PCG recordings", COLORS["slate"])
    manifest = Node(
        "manifest",
        4.2,
        5.4,
        2.5,
        1.4,
        "Manifest builder\nlabels + SHA-256 dedup\nlabel conflicts + grouped splits",
        COLORS["blue"],
    )
    features = Node(
        "features",
        7.4,
        5.4,
        2.3,
        1.4,
        "Feature extraction\n2000 Hz, 2 s / 5 s windows\nMFCC / ZCR / Mel",
        COLORS["green"],
    )
    benchmark = Node(
        "benchmark",
        10.6,
        5.4,
        2.5,
        1.5,
        "5-model benchmark\nDT, SVM, Custom CNN,\nResNet-18, Transformer-CNN",
        COLORS["violet"],
    )
    mlflow = Node("mlflow", 13.5, 5.4, 2.2, 1.2, "MLflow tracking\nmetrics + artifacts", COLORS["slate"])
    best = Node("best", 10.6, 2.4, 2.3, 1.1, "Select by\npathological Recall", COLORS["amber"])
    onnx = Node("onnx", 7.4, 2.4, 2.4, 1.2, "cardio_model.onnx\n+ meta (SHA-256)", COLORS["rose"])
    serving = Node("serving", 4.2, 2.4, 2.4, 1.2, "audio-engine\nONNX Runtime inference", COLORS["green"])

    for node in (pascal, manifest, features, benchmark, mlflow, best, onnx, serving):
        _draw_node(ax, node)

    _draw_edge(ax, pascal, manifest)
    _draw_edge(ax, manifest, features)
    _draw_edge(ax, features, benchmark)
    _draw_edge(ax, benchmark, mlflow, "runs")
    _draw_edge(ax, mlflow, best, "compare", rad=0.20)
    _draw_edge(ax, benchmark, best, rad=0.15)
    _draw_edge(ax, best, onnx, "export")
    _draw_edge(ax, onnx, serving, "deliverable")

    ax.text(
        0.5,
        0.4,
        "Current manifest: 3,725 kept / 59 skipped / 0 duplicates; "
        "train 2,608 / val 559 / test 558",
        fontsize=9,
        color=COLORS["text"],
        ha="left",
        va="bottom",
    )
    _save(fig, "02_data_training_pipeline", formats)


def generate_rag_pipeline(formats: list[str]) -> None:
    """Advanced RAG: parent retrieval + cross-encoder reranking + top-3."""
    fig, ax = _new_flow("Advanced RAG: parent retrieval + cross-encoder reranking", (0, 15), (0, 8))

    pdfs = Node("pdfs", 1.3, 5.2, 2.1, 1.2, "ESC PDFs +\nseed guidelines", COLORS["amber"])
    chunk = Node("chunk", 4.0, 5.2, 2.2, 1.2, "Parent pages +\nchild chunks", COLORS["blue"])
    embed = Node("embed", 6.8, 5.2, 2.4, 1.2, "FastEmbed dense\nembeddings (384-d)", COLORS["green"])
    qdrant = Node("qdrant", 9.6, 5.2, 2.1, 1.2, "Qdrant\ncosine search", COLORS["violet"])
    parent = Node("parent", 12.6, 5.2, 2.2, 1.2, "Parent Document\nRetrieval", COLORS["blue"])
    rerank = Node("rerank", 12.6, 2.3, 2.3, 1.2, "Cross-encoder\nreranking", COLORS["rose"])
    top3 = Node("top3", 9.6, 2.3, 2.1, 1.2, "Top-3 context", COLORS["amber"])
    llm = Node("llm", 6.8, 2.3, 2.4, 1.2, "ReasoningLLM-Agent\n+ evidence citations", COLORS["green"])

    for node in (pdfs, chunk, embed, qdrant, parent, rerank, top3, llm):
        _draw_node(ax, node)

    _draw_edge(ax, pdfs, chunk)
    _draw_edge(ax, chunk, embed)
    _draw_edge(ax, embed, qdrant)
    _draw_edge(ax, qdrant, parent)
    _draw_edge(ax, parent, rerank, "candidates")
    _draw_edge(ax, rerank, top3, "top-3")
    _draw_edge(ax, top3, llm, "grounded prompt")

    ax.text(
        0.5,
        0.4,
        "Evaluation (12 questions): Recall@3 = 1.000, MRR = 1.000; "
        "mean top-1 similarity 0.428 (hash) -> 0.897 (FastEmbed + reranker)",
        fontsize=9,
        color=COLORS["text"],
        ha="left",
        va="bottom",
    )
    _save(fig, "03_rag_pipeline", formats)


def _load_manifest(path: Path) -> dict[str, Any]:
    return _load_json(path)


def generate_data_quality(manifest_path: Path, formats: list[str]) -> None:
    """Class balance, grouped splits, duration distribution, and cleaning reasons."""
    manifest = _load_manifest(manifest_path)
    records = manifest["records"]
    skipped = manifest["skipped"]

    labels = Counter(record["label"] for record in records)
    splits = Counter(record.get("split", "unassigned") for record in records)
    durations = [float(record["duration_s"]) for record in records]
    skipped_reasons = Counter(item["reason"] for item in skipped)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("PCG manifest: class distribution, grouped splits, and cleaning", fontsize=15, weight="bold")

    labels_order = ["normal", "pathological"]
    label_values = [labels.get(label, 0) for label in labels_order]
    axes[0, 0].bar(labels_order, label_values, color=["#2b7bba", "#d95f02"])
    axes[0, 0].set_title("Class balance")
    axes[0, 0].set_ylabel("Recordings")
    for index, value in enumerate(label_values):
        axes[0, 0].text(index, value + max(label_values) * 0.01, str(value), ha="center", fontsize=9)

    split_order = ["train", "val", "test"]
    split_values = [splits.get(split, 0) for split in split_order]
    axes[0, 1].bar(split_order, split_values, color=["#4c72b0", "#55a868", "#c44e52"])
    axes[0, 1].set_title("Grouped split sizes")
    axes[0, 1].set_ylabel("Recordings")
    for index, value in enumerate(split_values):
        axes[0, 1].text(index, value + max(split_values) * 0.01, str(value), ha="center", fontsize=9)

    axes[1, 0].hist(durations, bins=40, color="#2b7bba", alpha=0.85)
    axes[1, 0].set_title("Recording duration distribution")
    axes[1, 0].set_xlabel("seconds")
    axes[1, 0].set_ylabel("Recordings")

    if skipped_reasons:
        reason_names = list(skipped_reasons)
        reason_values = [skipped_reasons[name] for name in reason_names]
        axes[1, 1].bar(reason_names, reason_values, color="#d95f02")
        axes[1, 1].set_title("Skipped recordings")
        axes[1, 1].set_ylabel("Count")
        for index, value in enumerate(reason_values):
            axes[1, 1].text(index, value + max(reason_values) * 0.02, str(value), ha="center", fontsize=9)
    else:
        axes[1, 1].text(0.5, 0.5, "No skipped recordings", ha="center", va="center")
        axes[1, 1].set_axis_off()

    conflicts = manifest.get("summary", {}).get("label_conflicts", [])
    axes[1, 1].text(
        0.99,
        0.97,
        f"duplicates removed: {manifest['summary']['duplicates_removed']}\n"
        f"label-conflict groups: {len(conflicts)}",
        transform=axes[1, 1].transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#CBD5E1"},
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "04_data_quality", formats)


def generate_benchmark_chart(benchmark_path: Path, formats: list[str]) -> None:
    """Grouped bar chart of the five-model subset benchmark."""
    data = _load_json(benchmark_path)
    results = data["results"]
    name_map = {
        "decision_tree": "Decision Tree",
        "svm_rbf": "SVM (RBF)",
        "custom_cnn": "Custom CNN",
        "resnet18_transfer": "ResNet-18",
        "transformer_cnn_hybrid": "Transformer-CNN",
    }
    names = [name_map.get(result["name"], result["name"]) for result in results]
    metrics = [
        ("recall_pathological", "Recall"),
        ("precision_pathological", "Precision"),
        ("f1_pathological", "F1"),
        ("roc_auc", "AUC"),
    ]
    x = np.arange(len(names))
    width = 0.18
    colors = ["#2b7bba", "#55a868", "#dd8452", "#8172b3"]

    fig, ax = plt.subplots(figsize=(15, 6.5))
    for index, (key, label) in enumerate(metrics):
        values = [float(result[key]) for result in results]
        offset = (index - (len(metrics) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=label, color=colors[index])
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title("Five-model benchmark (report subset run)")
    ax.legend(ncol=4, loc="upper center", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    selected = name_map.get(data.get("selected_model", ""), data.get("selected_model", ""))
    ax.text(
        0.01,
        0.98,
        f"Subset: {data['max_files_per_class']} files/class, {data['epochs']} epoch, "
        f"no pretrained weights\n"
        f"Train windows: {data['n_train_windows']} | val windows: {data['n_val_windows']}\n"
        f"Selected by pathological recall: {selected}\n"
        "Committed full-data model: svm_rbf (recall 0.904, F1 0.882, AUC 0.913)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#CBD5E1", "alpha": 0.95},
    )
    fig.tight_layout()
    _save(fig, "05_benchmark_metrics", formats)


def _select_records(
    records: list[dict[str, Any]],
    max_recordings: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    by_label: dict[str, list[dict[str, Any]]] = {"normal": [], "pathological": []}
    for record in records:
        by_label.setdefault(record["label"], []).append(record)
    rng = random.Random(seed)
    for rows in by_label.values():
        rng.shuffle(rows)
    if max_recordings <= 0:
        return [record for rows in by_label.values() for record in rows]
    per_label = max(1, max_recordings // 2)
    return [
        record
        for label in ("normal", "pathological")
        for record in by_label.get(label, [])[:per_label]
    ]


def _training_val_records(data_dir: Path) -> list[dict[str, Any]]:
    paths, labels = discover_wav_files(data_dir)
    _, val_paths, _, val_labels = train_test_split(
        paths,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )
    return [
        {
            "absolute_path": str(path),
            "label": "pathological" if label == 1 else "normal",
        }
        for path, label in zip(val_paths, val_labels, strict=True)
    ]


def _evaluate_model(
    records: list[dict[str, Any]],
    model_path: Path,
    meta_path: Path,
    max_recordings: int,
    output_name: str,
    title: str,
    formats: list[str],
) -> None:
    selected = _select_records(records, max_recordings)
    if not selected:
        print(f"  skipped {output_name}: no records")
        return

    settings = Settings()
    classifier = OnnxAudioClassifier(
        model_path=model_path,
        meta_path=meta_path if meta_path.is_file() else None,
    )
    y_true_window: list[int] = []
    y_score_window: list[float] = []
    y_true_record: list[int] = []
    y_score_record: list[float] = []
    print(f"  evaluating {len(selected)} recordings for {output_name}...")
    for index, record in enumerate(selected, start=1):
        path = Path(record.get("absolute_path") or record["path"])
        try:
            pre = preprocess_wav_bytes(path.read_bytes(), settings)
            probabilities, aggregated, _ = classifier.predict_windows(
                pre.windows, settings
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  skipped {path.name}: {exc}")
            continue
        label = 1 if record["label"] == "pathological" else 0
        y_true_record.append(label)
        y_score_record.append(float(aggregated))
        y_true_window.extend([label] * len(probabilities))
        y_score_window.extend(float(probability) for probability in probabilities)
        if index % 25 == 0:
            print(f"    {index}/{len(selected)}")

    if len(set(y_true_window)) < 2:
        print(f"  skipped {output_name}: only one class in the selected subset")
        return

    threshold = classifier.threshold
    y_pred_window = [1 if score >= threshold else 0 for score in y_score_window]
    cm = confusion_matrix(y_true_window, y_pred_window, labels=[0, 1])
    window_recall = recall_score(
        y_true_window, y_pred_window, pos_label=1, zero_division=0
    )
    window_precision = precision_score(
        y_true_window, y_pred_window, pos_label=1, zero_division=0
    )
    fpr, tpr, _ = roc_curve(y_true_window, y_score_window)
    window_auc = auc(fpr, tpr)

    y_pred_record = [1 if score >= threshold else 0 for score in y_score_record]
    record_recall = recall_score(
        y_true_record, y_pred_record, pos_label=1, zero_division=0
    )
    record_precision = precision_score(
        y_true_record, y_pred_record, pos_label=1, zero_division=0
    )
    print(
        f"  {output_name}: {len(y_true_window)} windows / {len(y_true_record)} recordings | "
        f"window recall={window_recall:.3f} precision={window_precision:.3f} "
        f"auc={window_auc:.3f} | recording recall={record_recall:.3f} "
        f"precision={record_precision:.3f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"{title}: {classifier.metadata.name} v{classifier.metadata.version}",
        fontsize=14,
        weight="bold",
    )

    image = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title(f"Window-level confusion (threshold={threshold:.2f})")
    axes[0].set_xlabel("Predicted label")
    axes[0].set_ylabel("True label")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["normal", "pathological"])
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["normal", "pathological"])
    for row in range(2):
        for column in range(2):
            value = int(cm[row, column])
            axes[0].text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=13,
                color="white" if value > cm.max() / 2 else COLORS["text"],
            )
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04)

    axes[1].plot(
        fpr,
        tpr,
        color="#2b7bba",
        linewidth=2,
        label=f"Window-level ROC (AUC = {window_auc:.3f})",
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1)
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("False positive rate")
    axes[1].set_ylabel("True positive rate")
    axes[1].set_title("Window-level ROC curve")
    axes[1].legend(loc="lower right", frameon=False)
    axes[1].grid(alpha=0.25)

    meta_json = _load_json(meta_path) if meta_path.is_file() else {}
    meta_text = (
        f"Subset: {len(y_true_window)} windows / {len(y_true_record)} recordings\n"
        f"Window: Recall={window_recall:.3f} | Precision={window_precision:.3f} | "
        f"AUC={window_auc:.3f}\n"
        f"Recording: Recall={record_recall:.3f} | Precision={record_precision:.3f}\n"
        "Committed meta (window-level full validation):\n"
        f"Recall={meta_json.get('recall_pathological', 'n/a')} | "
        f"F1={meta_json.get('f1_pathological', 'n/a')} | "
        f"AUC={meta_json.get('roc_auc', 'n/a')}"
    )
    fig.text(0.02, 0.02, meta_text, fontsize=8, va="bottom", ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    _save(fig, output_name, formats)


def generate_confusion_roc(
    manifest_path: Path,
    data_dir: Path,
    model_path: Path,
    meta_path: Path,
    max_recordings: int,
    formats: list[str],
) -> None:
    """Evaluate the committed model on training and manifest validation splits."""
    if not model_path.is_file():
        print(f"  skipped confusion/ROC: model not found at {model_path}")
        return

    try:
        training_records = _training_val_records(data_dir)
    except FileNotFoundError:
        print(f"  skipped training-val evaluation: {data_dir} not found")
    else:
        _evaluate_model(
            records=training_records,
            model_path=model_path,
            meta_path=meta_path,
            max_recordings=max_recordings,
            output_name="06_best_model_confusion_roc",
            title="Training validation split (reconstructed defaults)",
            formats=formats,
        )

    manifest = _load_manifest(manifest_path)
    manifest_records = [
        record for record in manifest["records"] if record.get("split") == "val"
    ]
    _evaluate_model(
        records=manifest_records,
        model_path=model_path,
        meta_path=meta_path,
        max_recordings=max_recordings,
        output_name="06b_manifest_validation",
        title="Independent manifest validation split",
        formats=formats,
    )


def _read_mlflow_metric(path: Path) -> list[tuple[int, float]]:
    rows: list[tuple[int, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 3:
            try:
                rows.append((int(parts[2]), float(parts[1])))
            except ValueError:
                continue
    rows.sort()
    return rows


def generate_finetuning_loss(mlruns_dir: Path, formats: list[str]) -> None:
    """Plot QLoRA loss and token accuracy from the local MLflow run."""
    loss_files = sorted(
        mlruns_dir.glob("*/*/metrics/loss"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not loss_files:
        print(f"  skipped fine-tuning loss: no MLflow metrics under {mlruns_dir}")
        return
    loss_path = max(loss_files, key=lambda path: len(_read_mlflow_metric(path)))
    loss_rows = _read_mlflow_metric(loss_path)
    if not loss_rows:
        print("  skipped fine-tuning loss: empty loss metric")
        return
    metrics_dir = loss_path.parent
    run_dir = metrics_dir.parent

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("QLoRA fine-tuning: Qwen2.5-7B-Instruct, 4-bit", fontsize=14, weight="bold")

    steps = [step for step, _ in loss_rows]
    losses = [value for _, value in loss_rows]
    print(
        f"  QLoRA run={run_dir.name} steps={len(loss_rows)} "
        f"loss {losses[0]:.4f} -> {losses[-1]:.4f}"
    )
    axes[0].plot(steps, losses, color="#c44e52", linewidth=2, marker="o", markersize=3)
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("loss")
    axes[0].grid(alpha=0.25)

    accuracy_path = metrics_dir / "mean_token_accuracy"
    if accuracy_path.is_file():
        accuracy_rows = _read_mlflow_metric(accuracy_path)
        if accuracy_rows:
            axes[1].plot(
                [step for step, _ in accuracy_rows],
                [value for _, value in accuracy_rows],
                color="#2b7bba",
                linewidth=2,
            )
            axes[1].set_title("Mean token accuracy")
            axes[1].set_xlabel("step")
            axes[1].set_ylabel("accuracy")
            axes[1].grid(alpha=0.25)
        else:
            axes[1].set_axis_off()
    else:
        axes[1].set_axis_off()

    fig.text(
        0.02,
        0.02,
        f"MLflow run: {run_dir.name} | steps: {len(loss_rows)} | "
        f"initial loss: {losses[0]:.4f} | final loss: {losses[-1]:.4f}",
        fontsize=8,
        va="bottom",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    _save(fig, "07_finetuning_loss", formats)


def generate_rag_evaluation(rag_eval_path: Path, formats: list[str]) -> None:
    """Compare hash and FastEmbed retrieval configurations."""
    data = _load_json(rag_eval_path)
    configs = data["configs"]
    names = [config["name"] for config in configs]
    metrics = [
        ("recall_at_3", "Recall@3"),
        ("mrr", "MRR"),
        ("mean_top1", "Mean top-1"),
    ]
    x = np.arange(len(names))
    width = 0.24
    colors = ["#55a868", "#4c72b0", "#dd8452"]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for index, (key, label) in enumerate(metrics):
        values = [float(config[key]) for config in configs]
        offset = (index - (len(metrics) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=label, color=colors[index])
        for bar, value in zip(bars, values, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title("RAG retrieval evaluation (12 questions, top-3)")
    ax.legend(ncol=3, loc="upper center", frameon=False)
    ax.grid(axis="y", alpha=0.25)
    corpus_labels = " | ".join(f"{config['name']}: {config['corpus']}" for config in configs)
    ax.text(
        0.01,
        0.98,
        f"Corpus: {corpus_labels}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#CBD5E1", "alpha": 0.95},
    )
    fig.tight_layout()
    _save(fig, "08_rag_evaluation", formats)


def generate_multi_agent_flow(formats: list[str]) -> None:
    """LangGraph agents with input, evidence, and output guardrails."""
    fig, ax = _new_flow("Multi-agent orchestration and guardrails", (0, 15), (0, 10))

    input_node = Node("input", 1.2, 4.8, 2.0, 1.1, "PCG + optional prompt\nvalidated at gateway", COLORS["slate"])
    audio = Node("audio", 3.9, 4.8, 2.4, 1.2, "AudioAgent\nONNX classification\nsignal quality", COLORS["green"])
    rag = Node("rag", 6.8, 4.8, 2.6, 1.3, "KnowledgeRAG-Agent\nuntrusted evidence scan\nparent retrieval + rerank", COLORS["amber"])
    llm = Node("llm", 9.8, 4.8, 2.6, 1.3, "ReasoningLLM-Agent\ngrounded prompt\noutput sanitization", COLORS["rose"])
    output = Node("output", 12.8, 4.8, 2.1, 1.3, "ClinicalAssessment\nsummary + urgency\n+ citations", COLORS["blue"])

    input_guard = Node("input_guard", 3.9, 7.6, 2.5, 1.1, "Input guardrails\nWAV / PII / injection", COLORS["violet"])
    evidence_guard = Node("evidence_guard", 6.8, 7.6, 2.6, 1.1, "Evidence guardrails\ninjection scan + wrap", COLORS["violet"])
    output_guard = Node("output_guard", 9.8, 7.6, 2.6, 1.1, "Output guardrails\nno definitive diagnosis\nlength + citations", COLORS["violet"])
    telemetry = Node("telemetry", 6.8, 1.9, 2.6, 1.0, "MLflow telemetry\nlatency + citation count", COLORS["slate"])

    for node in (input_node, audio, rag, llm, output, input_guard, evidence_guard, output_guard, telemetry):
        _draw_node(ax, node)

    _draw_edge(ax, input_node, audio)
    _draw_edge(ax, audio, rag)
    _draw_edge(ax, rag, llm)
    _draw_edge(ax, llm, output)
    _draw_edge(ax, input_guard, audio, "applies", dashed=True)
    _draw_edge(ax, evidence_guard, rag, "applies", dashed=True)
    _draw_edge(ax, output_guard, llm, "applies", dashed=True)
    _draw_edge(ax, audio, telemetry, "metrics", dashed=True, rad=-0.10)
    _draw_edge(ax, rag, telemetry, "metrics", dashed=True, rad=0.0)
    _draw_edge(ax, llm, telemetry, "metrics", dashed=True, rad=0.10)

    _save(fig, "09_multi_agent_flow", formats)


def generate_ci_pipeline(formats: list[str]) -> None:
    """CI/CD/CT pipeline from lint to end-to-end smoke."""
    fig, ax = _new_flow("CI/CD/CT pipeline", (0, 15), (0, 8))

    code = Node("code", 1.2, 4.0, 2.0, 1.1, "Push / pull request", COLORS["slate"])
    lint = Node("lint", 4.1, 6.0, 2.3, 1.2, "Lint + tests\nper-service coverage\nfloors", COLORS["blue"])
    data = Node("data", 4.1, 4.0, 2.3, 1.2, "Data scripts\ntests + coverage", COLORS["green"])
    ft = Node("ft", 4.1, 2.0, 2.3, 1.2, "Fine-tuning tests\n+ coverage", COLORS["amber"])
    build = Node("build", 7.6, 4.0, 2.5, 1.2, "Docker build\n6 images + GHA\nlayer cache", COLORS["violet"])
    e2e = Node("e2e", 10.8, 4.0, 2.5, 1.3, "Compose end-to-end\nhealth checks -> MLflow\n-> /analyze_pcg", COLORS["rose"])
    artifacts = Node("artifacts", 13.7, 4.0, 2.1, 1.1, "Coverage artifacts\n+ deploy artifacts", COLORS["green"])

    for node in (code, lint, data, ft, build, e2e, artifacts):
        _draw_node(ax, node)

    _draw_edge(ax, code, lint)
    _draw_edge(ax, code, data)
    _draw_edge(ax, code, ft)
    _draw_edge(ax, lint, build)
    _draw_edge(ax, data, build)
    _draw_edge(ax, ft, build)
    _draw_edge(ax, build, e2e)
    _draw_edge(ax, e2e, artifacts)

    _save(fig, "10_ci_cd_pipeline", formats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CardioAgent-Ops report figures")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--rag-eval", type=Path, default=RAG_EVAL_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--meta", type=Path, default=META_PATH)
    parser.add_argument("--mlruns", type=Path, default=MLRUNS_DIR)
    parser.add_argument("--max-recordings", type=int, default=160)
    parser.add_argument("--formats", default="png,pdf")
    args = parser.parse_args()

    formats = [item.strip() for item in args.formats.split(",") if item.strip()]
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating architecture and pipeline diagrams...")
    generate_architecture(formats)
    generate_data_training_pipeline(formats)
    generate_rag_pipeline(formats)
    generate_multi_agent_flow(formats)
    generate_ci_pipeline(formats)

    print("Generating data and model evaluation figures...")
    if args.manifest.is_file():
        generate_data_quality(args.manifest, formats)
    else:
        print(f"  skipped data quality: manifest not found at {args.manifest}")
    if args.benchmark.is_file():
        generate_benchmark_chart(args.benchmark, formats)
    else:
        print(f"  skipped benchmark chart: {args.benchmark} not found")
    if args.manifest.is_file():
        generate_confusion_roc(
            manifest_path=args.manifest,
            data_dir=DATA_DIR,
            model_path=args.model,
            meta_path=args.meta,
            max_recordings=args.max_recordings,
            formats=formats,
        )
    else:
        print("  skipped confusion/ROC: manifest not available")
    generate_finetuning_loss(args.mlruns, formats)
    if args.rag_eval.is_file():
        generate_rag_evaluation(args.rag_eval, formats)
    else:
        print(f"  skipped RAG evaluation: {args.rag_eval} not found")

    print(f"Figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()

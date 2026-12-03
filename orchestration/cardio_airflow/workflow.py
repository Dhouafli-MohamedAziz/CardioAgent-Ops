"""Privacy-conscious helpers for CardioAgent-Ops Airflow tasks."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


def exception_type_from_stderr(stderr: str) -> str:
    """Extract only the final exception class, never paths or record details."""
    for line in reversed(stderr.splitlines()):
        match = re.search(r"\b([A-Za-z_][A-Za-z0-9]*(?:Error|Exception)):", line)
        if match:
            return match.group(1)
    return "unknown"


def run_artifact_dir(root: Path, run_id: str) -> Path:
    """Return a stable run directory without embedding the Airflow run ID."""
    run_hash = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16]
    return root / run_hash


def validate_manifest(path: Path) -> dict[str, int]:
    """Validate a generated manifest and return only aggregate safe counts."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    summary = manifest.get("summary", {})
    label_counts = summary.get("label_counts", {})
    kept = summary.get("kept", 0)
    if (
        not isinstance(kept, int)
        or kept < 1
        or not isinstance(label_counts, dict)
        or label_counts.get("normal", 0) < 1
        or label_counts.get("pathological", 0) < 1
    ):
        raise ValueError(
            "Manifest must contain records from both normal and pathological classes"
        )
    return {
        "kept": kept,
        "normal": int(label_counts["normal"]),
        "pathological": int(label_counts["pathological"]),
    }


def validate_candidate(
    candidate_dir: Path,
    model_file_name: str,
    model_meta_file_name: str,
) -> dict[str, Any]:
    """Check candidate model outputs and return only model name and metrics."""
    model_path = candidate_dir / model_file_name
    metadata_path = candidate_dir / model_meta_file_name
    report_path = candidate_dir / "benchmark_report.json"
    for artifact_path in (model_path, metadata_path, report_path):
        if not artifact_path.is_file() or artifact_path.stat().st_size == 0:
            raise ValueError("Candidate model is missing a required artifact")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    model_name = metadata.get("name")
    selected_model = report.get("selected_model")
    recall = metadata.get("recall_pathological")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Candidate metadata is missing the selected model name")
    if model_name != selected_model:
        raise ValueError("Candidate metadata and benchmark report disagree")
    if not isinstance(recall, (float, int)) or not math.isfinite(recall):
        raise ValueError("Candidate recall metric must be finite")
    if not 0.0 <= recall <= 1.0:
        raise ValueError("Candidate recall metric must be between zero and one")

    return {"model_name": model_name, "recall_pathological": float(recall)}

"""Shared manifest helpers for reproducible PCG data engineering."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
NORMAL = "normal"
PATHOLOGICAL = "pathological"

_NORMAL_TOKENS = {"normal", "n", "healthy", "physiological"}
_PATHOLOGICAL_TOKENS = {
    "abnormal",
    "pathological",
    "pathologic",
    "murmur",
    "disease",
    "positive",
}
_EXCLUDED_TOKENS = {
    "other",
    "noisy",
    "unknown",
    "artifact",
    "unlabelled",
    "unlabeled",
}


def normalize_label(raw_label: str | None) -> str | None:
    """Map heterogeneous dataset labels to ``normal``/``pathological``/``None``."""
    if not raw_label:
        return None
    token = raw_label.strip().lower()
    if token in _NORMAL_TOKENS:
        return NORMAL
    if token in _PATHOLOGICAL_TOKENS:
        return PATHOLOGICAL
    if token in _EXCLUDED_TOKENS:
        return None
    if "normal" in token:
        return NORMAL
    if any(part in token for part in ("abnormal", "patholog", "murmur")):
        return PATHOLOGICAL
    return None


def compute_window_count(
    n_samples: int,
    sample_rate: int,
    window_s: float,
    hop_s: float,
) -> int:
    """Return the number of complete sliding windows for a signal."""
    if n_samples <= 0 or sample_rate <= 0 or window_s <= 0 or hop_s <= 0:
        return 0
    window_samples = round(window_s * sample_rate)
    hop_samples = round(hop_s * sample_rate)
    if window_samples <= 0 or hop_samples <= 0 or n_samples < window_samples:
        return 0
    return (n_samples - window_samples) // hop_samples + 1


def label_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count records by normalized label."""
    return dict(Counter(str(record["label"]) for record in records))


def split_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count records by split assignment."""
    return dict(Counter(str(record.get("split", "unassigned")) for record in records))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON payload, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON payload or raise a clear error."""
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

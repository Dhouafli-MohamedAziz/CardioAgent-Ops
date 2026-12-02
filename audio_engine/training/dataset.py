"""Dataset discovery, recording-level splitting, and shared feature extraction."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from app.config import Settings
from app.errors import AudioEngineError
from app.features import extract_batch_1d_features, extract_batch_mel_spectrograms
from app.preprocessing import preprocess_wav_bytes

logger = logging.getLogger("audio_engine.training")

_LABEL_MAP = {
    "normal": 0,
    "abnormal": 1,
    "pathological": 1,
}


@dataclass(frozen=True)
class DatasetSplits:
    """Train/validation feature matrices and binary labels (0=normal, 1=pathological)."""

    x_1d_train: np.ndarray
    x_1d_val: np.ndarray
    x_2d_train: np.ndarray
    x_2d_val: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray


def discover_wav_files(
    data_dir: Path,
    max_files_per_class: int | None = None,
) -> tuple[list[Path], list[int]]:
    """Discover WAV recordings under normal/abnormal class directories."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    paths: list[Path] = []
    labels: list[int] = []

    for class_dir in sorted(data_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        name = class_dir.name.lower()
        if name.startswith(".") or name == "__macosx":
            continue
        if name not in _LABEL_MAP:
            continue

        label = _LABEL_MAP[name]
        wavs = sorted(
            p
            for p in class_dir.rglob("*.wav")
            if not p.name.startswith(".") and "__MACOSX" not in p.parts
        )
        if max_files_per_class is not None:
            wavs = wavs[:max_files_per_class]

        paths.extend(wavs)
        labels.extend([label] * len(wavs))

    if not paths:
        raise ValueError(f"No WAV files found under {data_dir}")
    return paths, labels


def _extract_windows_for_records(
    paths: list[Path],
    labels: list[int],
    settings: Settings,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preprocess recordings using app.preprocessing and extract 1D & 2D features."""
    x_1d_list: list[np.ndarray] = []
    x_2d_list: list[np.ndarray] = []
    y_list: list[int] = []
    skipped = 0

    for path, label in zip(paths, labels, strict=True):
        try:
            pre = preprocess_wav_bytes(path.read_bytes(), settings)
            x_1d_list.append(extract_batch_1d_features(pre.windows, settings))
            x_2d_list.append(extract_batch_mel_spectrograms(pre.windows, settings))
            y_list.extend([label] * len(pre.windows))
        except AudioEngineError:
            skipped += 1

    if skipped:
        logger.warning("skipped_unusable_recordings count=%d", skipped)
    if not y_list:
        raise ValueError("No valid audio windows extracted from dataset.")

    return (
        np.concatenate(x_1d_list, axis=0),
        np.concatenate(x_2d_list, axis=0),
        np.asarray(y_list, dtype=np.int64),
    )


def build_dataset_splits(
    data_dir: Path,
    settings: Settings,
    val_size: float = 0.2,
    seed: int = 42,
    max_files_per_class: int | None = None,
) -> DatasetSplits:
    """Split recordings stratifying by class before windowing to prevent data leakage."""
    paths, labels = discover_wav_files(
        data_dir=data_dir,
        max_files_per_class=max_files_per_class,
    )
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths,
        labels,
        test_size=val_size,
        stratify=labels,
        random_state=seed,
    )

    x_1d_train, x_2d_train, y_train = _extract_windows_for_records(
        train_paths, train_labels, settings
    )
    x_1d_val, x_2d_val, y_val = _extract_windows_for_records(
        val_paths, val_labels, settings
    )

    return DatasetSplits(
        x_1d_train=x_1d_train,
        x_1d_val=x_1d_val,
        x_2d_train=x_2d_train,
        x_2d_val=x_2d_val,
        y_train=y_train,
        y_val=y_val,
    )


def build_dataset_splits_from_manifest(
    manifest_path: Path,
    settings: Settings,
    train_split: str = "train",
    val_split: str = "val",
) -> DatasetSplits:
    """Build train/validation features from a data-engineering manifest.

    The manifest must contain ``records`` with ``path``/``absolute_path``,
    ``label`` (``normal`` or ``pathological``), and ``split`` fields. If the
    requested validation split is empty, the test split is used as a fallback.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("records", [])
    if not records:
        raise ValueError("Manifest contains no records.")

    label_map = {"normal": 0, "pathological": 1}
    for record in records:
        if record.get("label") not in label_map:
            raise ValueError(
                f"Unsupported manifest label: {record.get('label')!r}"
            )

    train_records = [
        record for record in records if record.get("split") == train_split
    ]
    val_records = [
        record for record in records if record.get("split") == val_split
    ]
    if not val_records:
        val_records = [
            record for record in records if record.get("split") == "test"
        ]
    if not train_records or not val_records:
        raise ValueError(
            "Manifest must contain non-empty train and validation (or test) splits."
        )

    def _paths_and_labels(
        rows: list[dict[str, object]],
    ) -> tuple[list[Path], list[int]]:
        paths = [
            Path(str(row.get("absolute_path") or row["path"])) for row in rows
        ]
        labels = [label_map[str(row["label"])] for row in rows]
        return paths, labels

    train_paths, train_labels = _paths_and_labels(train_records)
    val_paths, val_labels = _paths_and_labels(val_records)

    x_1d_train, x_2d_train, y_train = _extract_windows_for_records(
        train_paths, train_labels, settings
    )
    x_1d_val, x_2d_val, y_val = _extract_windows_for_records(
        val_paths, val_labels, settings
    )

    return DatasetSplits(
        x_1d_train=x_1d_train,
        x_1d_val=x_1d_val,
        x_2d_train=x_2d_train,
        x_2d_val=x_2d_val,
        y_train=y_train,
        y_val=y_val,
    )

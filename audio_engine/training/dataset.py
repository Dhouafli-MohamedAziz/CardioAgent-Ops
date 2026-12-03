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
    """Train/validation/test features and binary labels (0=normal, 1=pathological)."""

    x_1d_train: np.ndarray
    x_1d_val: np.ndarray
    x_2d_train: np.ndarray
    x_2d_val: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    val_record_indices: np.ndarray
    x_1d_test: np.ndarray | None = None
    x_2d_test: np.ndarray | None = None
    y_test: np.ndarray | None = None
    test_record_indices: np.ndarray | None = None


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Preprocess recordings using app.preprocessing and extract 1D & 2D features."""
    x_1d_list: list[np.ndarray] = []
    x_2d_list: list[np.ndarray] = []
    y_list: list[int] = []
    record_indices: list[int] = []
    skipped = 0

    for record_index, (path, label) in enumerate(zip(paths, labels, strict=True)):
        try:
            pre = preprocess_wav_bytes(path.read_bytes(), settings)
            x_1d_list.append(extract_batch_1d_features(pre.windows, settings))
            x_2d_list.append(extract_batch_mel_spectrograms(pre.windows, settings))
            y_list.extend([label] * len(pre.windows))
            record_indices.extend([record_index] * len(pre.windows))
        except AudioEngineError:
            skipped += 1
        if (record_index + 1) % 100 == 0 or record_index + 1 == len(paths):
            logger.info(
                "FEATURE_EXTRACTION_PROGRESS records_done=%d records_total=%d",
                record_index + 1,
                len(paths),
            )

    if skipped:
        logger.warning("skipped_unusable_recordings count=%d", skipped)
    if not y_list:
        raise ValueError("No valid audio windows extracted from dataset.")

    return (
        np.concatenate(x_1d_list, axis=0),
        np.concatenate(x_2d_list, axis=0),
        np.asarray(y_list, dtype=np.int64),
        np.asarray(record_indices, dtype=np.int64),
    )


def build_dataset_splits(
    data_dir: Path,
    settings: Settings,
    val_size: float | None = None,
    seed: int = 42,
    max_files_per_class: int | None = None,
    test_size: float | None = None,
) -> DatasetSplits:
    """Split recordings into train/validation/test before windowing."""
    val_size = (
        settings.training_validation_split if val_size is None else val_size
    )
    test_size = settings.training_test_split if test_size is None else test_size
    if val_size <= 0.0 or test_size <= 0.0 or val_size + test_size >= 1.0:
        raise ValueError("Validation and test split sizes must be positive and sum below 1")

    paths, labels = discover_wav_files(
        data_dir=data_dir,
        max_files_per_class=max_files_per_class,
    )
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        paths,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=seed,
    )
    validation_fraction = val_size / (1.0 - test_size)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths,
        train_val_labels,
        test_size=validation_fraction,
        stratify=train_val_labels,
        random_state=seed,
    )

    x_1d_train, x_2d_train, y_train, _ = _extract_windows_for_records(
        train_paths, train_labels, settings
    )
    x_1d_val, x_2d_val, y_val, val_record_indices = _extract_windows_for_records(
        val_paths, val_labels, settings
    )
    (
        x_1d_test,
        x_2d_test,
        y_test,
        test_record_indices,
    ) = _extract_windows_for_records(test_paths, test_labels, settings)

    return DatasetSplits(
        x_1d_train=x_1d_train,
        x_1d_val=x_1d_val,
        x_2d_train=x_2d_train,
        x_2d_val=x_2d_val,
        y_train=y_train,
        y_val=y_val,
        val_record_indices=val_record_indices,
        x_1d_test=x_1d_test,
        x_2d_test=x_2d_test,
        y_test=y_test,
        test_record_indices=test_record_indices,
    )


def build_dataset_splits_from_manifest(
    manifest_path: Path,
    settings: Settings,
    train_split: str = "train",
    val_split: str = "val",
) -> DatasetSplits:
    """Build train/validation features and optional held-out test features.

    The manifest must contain ``records`` with ``path``/``absolute_path``,
    ``label`` (``normal`` or ``pathological``), and ``split`` fields. If the
    validation split is empty, this function fails rather than using the test
    split for model selection.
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
    if not train_records or not val_records:
        raise ValueError(
            "Manifest must contain non-empty train and validation splits."
        )
    test_records = [record for record in records if record.get("split") == "test"]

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
    if set(train_labels) != {0, 1} or set(val_labels) != {0, 1}:
        raise ValueError("Training and validation splits must each contain both classes")

    x_1d_train, x_2d_train, y_train, _ = _extract_windows_for_records(
        train_paths, train_labels, settings
    )
    x_1d_val, x_2d_val, y_val, val_record_indices = _extract_windows_for_records(
        val_paths, val_labels, settings
    )
    x_1d_test = x_2d_test = y_test = test_record_indices = None
    if test_records:
        test_paths, test_labels = _paths_and_labels(test_records)
        if set(test_labels) != {0, 1}:
            raise ValueError("Held-out test split must contain both classes")
        (
            x_1d_test,
            x_2d_test,
            y_test,
            test_record_indices,
        ) = _extract_windows_for_records(test_paths, test_labels, settings)

    return DatasetSplits(
        x_1d_train=x_1d_train,
        x_1d_val=x_1d_val,
        x_2d_train=x_2d_train,
        x_2d_val=x_2d_val,
        y_train=y_train,
        y_val=y_val,
        val_record_indices=val_record_indices,
        x_1d_test=x_1d_test,
        x_2d_test=x_2d_test,
        y_test=y_test,
        test_record_indices=test_record_indices,
    )

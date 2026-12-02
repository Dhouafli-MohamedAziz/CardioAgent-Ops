"""Offline tests for manifest-driven train/validation splits."""

import json
from pathlib import Path

import pytest

from app.config import Settings
from tests.test_audio import make_synthetic_wav
from training.dataset import build_dataset_splits_from_manifest


def _record(path: Path, label: str, split: str) -> dict[str, object]:
    return {
        "id": path.stem,
        "path": str(path),
        "absolute_path": str(path.resolve()),
        "label": label,
        "split": split,
    }


def _write_manifest(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        json.dumps({"schema_version": "1.0", "records": records}),
        encoding="utf-8",
    )


def test_manifest_splits_are_loaded_and_windowed(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    normal_train = data_dir / "normal_train.wav"
    abnormal_train = data_dir / "abnormal_train.wav"
    normal_val = data_dir / "normal_val.wav"
    abnormal_val = data_dir / "abnormal_val.wav"

    normal_train.write_bytes(make_synthetic_wav(duration_s=2.5, freq_hz=50.0))
    abnormal_train.write_bytes(
        make_synthetic_wav(duration_s=2.5, freq_hz=220.0)
    )
    normal_val.write_bytes(make_synthetic_wav(duration_s=2.5, freq_hz=60.0))
    abnormal_val.write_bytes(make_synthetic_wav(duration_s=2.5, freq_hz=240.0))

    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            _record(normal_train, "normal", "train"),
            _record(abnormal_train, "pathological", "train"),
            _record(normal_val, "normal", "val"),
            _record(abnormal_val, "pathological", "val"),
        ],
    )

    splits = build_dataset_splits_from_manifest(manifest_path, Settings())

    assert set(splits.y_train.tolist()) == {0, 1}
    assert set(splits.y_val.tolist()) == {0, 1}
    assert splits.x_1d_train.shape[0] == len(splits.y_train)
    assert splits.x_2d_train.shape[0] == len(splits.y_train)
    assert splits.x_1d_val.shape[0] == len(splits.y_val)
    assert splits.x_2d_train.ndim == 4
    assert splits.x_2d_train.shape[1] == 1


def test_manifest_falls_back_to_test_split(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_path = data_dir / "train.wav"
    test_path = data_dir / "test.wav"
    train_path.write_bytes(make_synthetic_wav(duration_s=2.5, freq_hz=50.0))
    test_path.write_bytes(make_synthetic_wav(duration_s=2.5, freq_hz=220.0))

    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            _record(train_path, "normal", "train"),
            _record(test_path, "pathological", "test"),
        ],
    )

    splits = build_dataset_splits_from_manifest(manifest_path, Settings())
    assert len(splits.y_train) > 0
    assert len(splits.y_val) > 0


def test_manifest_rejects_unknown_label(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    wav_path = data_dir / "unknown.wav"
    wav_path.write_bytes(make_synthetic_wav(duration_s=2.5))

    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [_record(wav_path, "unknown", "train")],
    )

    with pytest.raises(ValueError):
        build_dataset_splits_from_manifest(manifest_path, Settings())

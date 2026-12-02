"""Offline tests for class weights, oversampling, and WAV augmentation."""

import wave
from pathlib import Path

import numpy as np

from scripts.data.build_dataset import SourceSpec, build_manifest
from scripts.data.rebalance import (
    augment_records,
    compute_class_weights,
    counts_by_label,
    oversample_records,
    select_records,
)


def make_wav(
    path: Path,
    duration_s: float = 6.0,
    sample_rate: int = 2000,
    freq_hz: float = 90.0,
) -> None:
    """Write a deterministic 16-bit PCM sine-wave WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_s * sample_rate)
    samples = (
        0.3 * np.sin(2.0 * np.pi * freq_hz * np.arange(n_frames) / sample_rate)
    )
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def _manifest(tmp_path: Path) -> dict:
    root = tmp_path / "data"
    for index in range(6):
        make_wav(root / "normal" / f"n{index}.wav", freq_hz=90.0 + index)
    for index in range(2):
        make_wav(root / "abnormal" / f"a{index}.wav", freq_hz=220.0 + index)
    manifest = build_manifest(
        sources=[SourceSpec(name="test", path=root)],
        seed=1,
    )
    for record in manifest["records"]:
        record["split"] = "train"
    return manifest


def test_class_weights_and_split_selection(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    records = manifest["records"]
    assert counts_by_label(records) == {"normal": 6, "pathological": 2}

    weights = compute_class_weights(records)
    assert weights["normal"] == 8 / (2 * 6)
    assert weights["pathological"] == 8 / (2 * 2)

    assert len(select_records(records, "train")) == 8
    assert select_records(records, "val") == []


def test_oversample_balances_without_copying_files(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    balanced = oversample_records(manifest["records"], target_count=6)

    assert counts_by_label(balanced) == {"normal": 6, "pathological": 6}
    replicas = [record for record in balanced if record.get("replica")]
    assert len(replicas) == 4
    assert all(record["augmented"] is False for record in replicas)
    assert all(Path(record["absolute_path"]).is_file() for record in balanced)


def test_augment_writes_balanced_wav_copies(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    output_dir = tmp_path / "augmented"
    augmented = augment_records(
        manifest["records"],
        output_dir=output_dir,
        target_count=6,
        seed=42,
    )

    assert counts_by_label(augmented) == {"normal": 6, "pathological": 6}
    added = [record for record in augmented if record.get("augmented")]
    assert len(added) == 4
    assert all(record["augmentation"] in {"shift", "gain", "noise"} for record in added)
    assert all(record["parent_id"] for record in added)
    for record in added:
        path = Path(record["absolute_path"])
        assert path.is_file()
        assert path.parent == output_dir

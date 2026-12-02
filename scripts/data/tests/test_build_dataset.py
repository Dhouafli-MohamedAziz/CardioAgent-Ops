"""Offline tests for manifest building, cleaning, deduplication, and splits."""

import argparse
import csv
import wave
from pathlib import Path

import numpy as np
import pytest

from scripts.data.build_dataset import (
    SourceSpec,
    build_manifest,
    parse_split_ratios,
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


def _build_source(root: Path) -> None:
    make_wav(root / "normal" / "n1.wav", freq_hz=90.0)
    make_wav(root / "normal" / "n2.wav", freq_hz=100.0)
    make_wav(root / "abnormal" / "a1.wav", freq_hz=220.0)
    make_wav(root / "abnormal" / "a2.wav", freq_hz=240.0)
    make_wav(root / "normal" / "short.wav", duration_s=1.0)
    make_wav(root / "noisy" / "noisy.wav")
    (root / "normal" / "n1_dup.wav").write_bytes(
        (root / "normal" / "n1.wav").read_bytes()
    )
    (root / "normal" / "bad.wav").write_bytes(b"not a wav file")


def test_build_manifest_cleans_deduplicates_and_counts_windows(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    _build_source(source_root)

    manifest = build_manifest(
        sources=[SourceSpec(name="test", path=source_root)],
        target_sample_rate=2000,
        window_duration_s=2.0,
        window_hop_s=1.0,
        alt_window_duration_s=5.0,
        min_duration_s=2.0,
        seed=7,
        split_ratios=(0.5, 0.25, 0.25),
    )

    summary = manifest["summary"]
    assert summary["total_discovered"] == 8
    assert summary["kept"] == 4
    assert summary["duplicates_removed"] == 1
    assert summary["label_counts"] == {"normal": 2, "pathological": 2}

    reasons = {item["reason"] for item in manifest["skipped"]}
    assert {"excluded_or_unknown_label", "too_short", "unreadable_wav"} <= reasons

    for record in manifest["records"]:
        assert record["source"] == "test"
        assert record["n_windows_2s"] == 5
        assert record["n_windows_5s"] == 2
        assert record["split"] in {"train", "val", "test"}
        assert record["sha256"]
        assert Path(record["absolute_path"]).is_file()


def test_group_regex_keeps_patient_recordings_in_one_split(tmp_path: Path) -> None:
    root = tmp_path / "grouped"
    for name in ("p1_a.wav", "p1_b.wav", "p2_a.wav", "p3_a.wav"):
        make_wav(root / "normal" / name)
    for name in ("p4_a.wav", "p4_b.wav", "p5_a.wav"):
        make_wav(root / "abnormal" / name, freq_hz=220.0)

    manifest = build_manifest(
        sources=[SourceSpec(name="grouped", path=root)],
        group_regex=r"(p\d+)",
        seed=3,
        split_ratios=(0.5, 0.25, 0.25),
    )

    splits_by_patient: dict[str, set[str]] = {}
    for record in manifest["records"]:
        splits_by_patient.setdefault(record["patient_id"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in splits_by_patient.values())
    assert "p1" in splits_by_patient


def test_metadata_csv_supplies_label_and_patient_id(tmp_path: Path) -> None:
    root = tmp_path / "unlabeled"
    make_wav(root / "recordings" / "rec001.wav")
    make_wav(root / "recordings" / "rec002.wav", freq_hz=220.0)
    metadata_path = tmp_path / "metadata.csv"
    with metadata_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "patient_id"])
        writer.writeheader()
        writer.writerow(
            {
                "path": str(root / "recordings" / "rec001.wav"),
                "label": "normal",
                "patient_id": "patient-1",
            }
        )
        writer.writerow(
            {
                "path": str(root / "recordings" / "rec002.wav"),
                "label": "murmur",
                "patient_id": "patient-2",
            }
        )

    manifest = build_manifest(
        sources=[SourceSpec(name="unlabeled", path=root)],
        metadata_csv=metadata_path,
        seed=1,
    )
    by_name = {record["recording_id"]: record for record in manifest["records"]}
    assert by_name["rec001"]["label"] == "normal"
    assert by_name["rec001"]["patient_id"] == "patient-1"
    assert by_name["rec002"]["label"] == "pathological"
    assert by_name["rec002"]["patient_id"] == "patient-2"


def test_conflicting_labels_for_same_patient_are_excluded(tmp_path: Path) -> None:
    root = tmp_path / "conflict"
    make_wav(root / "normal" / "same.wav", freq_hz=90.0)
    make_wav(root / "abnormal" / "same.wav", freq_hz=220.0)

    excluded = build_manifest(
        sources=[SourceSpec(name="conflict", path=root)],
        conflict_policy="exclude",
    )
    assert excluded["summary"]["kept"] == 0
    assert excluded["summary"]["label_conflicts"] == [{"patient_id": "same"}]
    reasons = {item["reason"] for item in excluded["skipped"]}
    assert "label_conflict" in reasons

    kept = build_manifest(
        sources=[SourceSpec(name="conflict", path=root)],
        conflict_policy="keep",
    )
    assert kept["summary"]["kept"] == 2
    assert all(record["label_conflict"] is True for record in kept["records"])


def test_invalid_split_ratios_rejected() -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        parse_split_ratios("0.8,0.3,0.1")

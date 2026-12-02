"""Rebalance the PCG manifest by class weights, oversampling, or WAV augmentation.

Usage (from the repository root):

    python -m scripts.data.rebalance --manifest data/processed/manifest.json --strategy weights
    python -m scripts.data.rebalance --manifest data/processed/manifest.json --strategy oversample
    python -m scripts.data.rebalance --manifest data/processed/manifest.json --strategy augment

The ``weights`` strategy only writes a summary. ``oversample`` writes a balanced
manifest that reuses the original files. ``augment`` writes deterministic
shift/gain/noise variants of the minority class to ``--output-dir`` and a new
manifest that includes them.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from scripts.data.manifest import (
    PATHOLOGICAL,
    load_json,
    split_counts,
    write_json,
)

_TRANSFORMS = ("shift", "gain", "noise")


def counts_by_label(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count records by normalized label."""
    return dict(Counter(str(record["label"]) for record in records))


def compute_class_weights(records: list[dict[str, Any]]) -> dict[str, float]:
    """Return balanced class weights for the given records."""
    counts = counts_by_label(records)
    total = sum(counts.values())
    n_classes = len(counts)
    if total == 0 or n_classes == 0:
        return {}
    return {label: total / (n_classes * count) for label, count in counts.items()}


def select_records(records: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    """Select records for one split, or all records."""
    if split == "all":
        return list(records)
    return [record for record in records if record.get("split") == split]


def target_count_for(records: list[dict[str, Any]]) -> int:
    """Return the majority-class count used as the balance target."""
    counts = counts_by_label(records)
    return max(counts.values()) if counts else 0


def oversample_records(
    records: list[dict[str, Any]],
    target_count: int | None = None,
) -> list[dict[str, Any]]:
    """Duplicate minority-class records until every class reaches the target."""
    counts = counts_by_label(records)
    if not counts:
        return []
    majority = target_count or max(counts.values())
    balanced = list(records)
    for label, count in counts.items():
        if count == 0 or count >= majority:
            continue
        label_records = [record for record in records if record["label"] == label]
        needed = majority - count
        for index in range(needed):
            source = label_records[index % len(label_records)]
            replica = dict(source)
            replica["replica"] = index + 1
            replica["augmented"] = False
            balanced.append(replica)
    return balanced


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        raw = wav_file.readframes(wav_file.getnframes())
    if sample_width != 2:
        raise ValueError("Only 16-bit PCM WAV files can be augmented")
    return np.frombuffer(raw, dtype=np.int16).reshape(-1, channels).copy(), sample_rate


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(samples.shape[1])
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.astype(np.int16).tobytes())


def _augment_samples(
    samples: np.ndarray,
    sample_rate: int,
    transform: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if transform == "shift":
        shift = max(1, int(0.1 * sample_rate))
        augmented = np.zeros_like(samples)
        if rng.integers(0, 2) == 0:
            augmented[shift:] = samples[:-shift]
        else:
            augmented[:-shift] = samples[shift:]
        return augmented
    if transform == "gain":
        factor = 0.85 if rng.integers(0, 2) == 0 else 1.15
        return np.clip(
            samples.astype(np.float32) * factor, -32768, 32767
        ).astype(np.int16)
    if transform == "noise":
        signal = samples.astype(np.float64)
        rms = float(np.sqrt(np.mean(np.square(signal))))
        if rms <= 1e-9:
            return samples.copy()
        noise_std = rms / (10 ** (20.0 / 20.0))
        noise = rng.normal(0.0, noise_std, samples.shape)
        return np.clip(signal + noise, -32768, 32767).astype(np.int16)
    raise ValueError(f"Unknown augmentation transform: {transform}")


def augment_records(
    records: list[dict[str, Any]],
    output_dir: Path,
    target_count: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create deterministic augmented WAVs for the minority class."""
    counts = counts_by_label(records)
    if not counts:
        return []
    majority = target_count or max(counts.values())
    minority_label = (
        PATHOLOGICAL if PATHOLOGICAL in counts else min(counts, key=counts.get)
    )
    minority_records = [
        record for record in records if record["label"] == minority_label
    ]
    needed = majority - counts[minority_label]
    if needed <= 0:
        return list(records)

    rng = np.random.default_rng(seed)
    augmented_records = list(records)
    for index in range(needed):
        source = minority_records[index % len(minority_records)]
        source_path = Path(source.get("absolute_path") or source["path"])
        try:
            samples, sample_rate = _read_wav(source_path)
        except (wave.Error, ValueError, OSError):
            continue
        transform = _TRANSFORMS[index % len(_TRANSFORMS)]
        augmented = _augment_samples(samples, sample_rate, transform, rng)
        output_path = output_dir / f"{source['recording_id']}_aug{index:04d}.wav"
        _write_wav(output_path, augmented, sample_rate)
        augmented_record = dict(source)
        augmented_record.update(
            {
                "id": f"{source['id']}-aug{index:04d}",
                "path": str(output_path),
                "absolute_path": str(output_path.resolve()),
                "sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
                "size_bytes": output_path.stat().st_size,
                "augmented": True,
                "augmentation": transform,
                "parent_id": source["id"],
                "replica": index + 1,
            }
        )
        augmented_records.append(augmented_record)
    return augmented_records


def _update_manifest(
    manifest: dict[str, Any],
    records: list[dict[str, Any]],
    rebalance_summary: dict[str, Any],
) -> dict[str, Any]:
    updated = dict(manifest)
    updated["records"] = records
    updated["summary"] = dict(manifest.get("summary", {}))
    updated["summary"]["label_counts"] = counts_by_label(records)
    updated["summary"]["split_counts"] = split_counts(records)
    updated["rebalance"] = rebalance_summary
    return updated


def main() -> None:
    """CLI entry point for rebalancing the PCG manifest."""
    parser = argparse.ArgumentParser(description="Rebalance the PCG manifest")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/manifest.json"),
    )
    parser.add_argument(
        "--strategy",
        choices=("weights", "oversample", "augment"),
        default="weights",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test", "all"),
        default="train",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/rebalanced"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-count", type=int, default=None)
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    selected = select_records(manifest["records"], args.split)
    before_selected = counts_by_label(selected)
    before_all = counts_by_label(manifest["records"])
    target = args.target_count or target_count_for(selected)
    class_weights = compute_class_weights(selected)

    rebalance_summary: dict[str, Any] = {
        "strategy": args.strategy,
        "split": args.split,
        "before": before_selected,
        "after": before_selected,
        "before_all": before_all,
        "after_all": before_all,
        "class_weights": class_weights,
        "target_count": target,
    }

    output_manifest: Path | None = None
    if args.strategy == "oversample":
        other_records = [
            record for record in manifest["records"] if record not in selected
        ]
        balanced_selected = oversample_records(selected, target)
        balanced_all = other_records + balanced_selected
        rebalance_summary["after"] = counts_by_label(balanced_selected)
        rebalance_summary["after_all"] = counts_by_label(balanced_all)
        rebalance_summary["oversampled_records"] = len(balanced_selected) - len(selected)
        updated = _update_manifest(manifest, balanced_all, rebalance_summary)
        output_manifest = args.output_dir / "manifest_balanced.json"
        write_json(output_manifest, updated)
    elif args.strategy == "augment":
        other_records = [
            record for record in manifest["records"] if record not in selected
        ]
        augmented_selected = augment_records(
            selected,
            output_dir=args.output_dir / "augmented",
            target_count=target,
            seed=args.seed,
        )
        augmented_all = other_records + augmented_selected
        rebalance_summary["after"] = counts_by_label(augmented_selected)
        rebalance_summary["after_all"] = counts_by_label(augmented_all)
        rebalance_summary["augmented_records"] = (
            len(augmented_selected) - len(selected)
        )
        updated = _update_manifest(manifest, augmented_all, rebalance_summary)
        output_manifest = args.output_dir / "manifest_augmented.json"
        write_json(output_manifest, updated)

    write_json(args.output_dir / "rebalance_summary.json", rebalance_summary)
    print(f"Strategy: {args.strategy} | split: {args.split}")
    print(
        f"Selected split: {rebalance_summary['before']} -> "
        f"{rebalance_summary['after']}"
    )
    print(
        f"Full manifest: {rebalance_summary['before_all']} -> "
        f"{rebalance_summary['after_all']}"
    )
    print(f"Class weights: {class_weights}")
    if output_manifest is not None:
        print(f"Manifest: {output_manifest}")
    print(f"Summary: {args.output_dir / 'rebalance_summary.json'}")


if __name__ == "__main__":
    main()

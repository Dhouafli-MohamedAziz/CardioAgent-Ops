"""Build a reproducible PASCAL + PhysioNet PCG manifest with cleaning and splits.

Usage (from the repository root):

    python -m scripts.data.build_dataset \
        --source pascal:data/raw/PASCAL \
        --source physionet:data/raw/PhysioNet \
        --output data/processed/manifest.json

The current repository ships a pre-merged dataset, so a single source can be
used:

    python -m scripts.data.build_dataset \
        --source ourdataset:data/ourdataset/ourdataset/train \
        --output data/processed/manifest.json

Label sources are resolved in this order: metadata CSV, parent directory name,
then a sidecar ``.txt`` annotation. Duplicate recordings are removed by
SHA-256. Splits are grouped by ``patient_id`` (recording ID by default) so
windows from the same recording never cross train/val/test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
import wave
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.data.manifest import (
    SCHEMA_VERSION,
    compute_window_count,
    label_counts,
    normalize_label,
    split_counts,
    write_json,
)

_EXCLUDED_DIRS = {"__MACOSX", "__pycache__", ".git", ".ipynb_checkpoints"}


@dataclass(frozen=True)
class SourceSpec:
    """A named dataset root to ingest."""

    name: str
    path: Path


def parse_source_spec(value: str) -> SourceSpec:
    """Parse ``NAME:PATH`` while supporting Windows drive letters."""
    if ":" not in value:
        raise argparse.ArgumentTypeError("Source must be NAME:PATH")
    name, raw_path = value.split(":", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("Source must be NAME:PATH")
    path = Path(raw_path)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"Source directory not found: {path}")
    return SourceSpec(name=name, path=path)


def parse_split_ratios(value: str) -> tuple[float, float, float]:
    """Parse ``train,val,test`` ratios that sum to 1.0."""
    try:
        parts = [float(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Split ratios must be numeric") from exc
    if (
        len(parts) != 3
        or any(part < 0.0 for part in parts)
        or abs(sum(parts) - 1.0) > 1e-6
    ):
        raise argparse.ArgumentTypeError(
            "Split ratios must be three non-negative numbers summing to 1.0"
        )
    return parts[0], parts[1], parts[2]


def discover_wav_files(root: Path) -> list[Path]:
    """Return sorted WAV paths, skipping hidden and macOS metadata directories."""
    return sorted(
        path
        for path in root.rglob("*.wav")
        if not any(part in _EXCLUDED_DIRS or part.startswith(".") for part in path.parts)
    )


def read_wav_header(path: Path) -> dict[str, Any]:
    """Read WAV header fields without decoding the full signal."""
    with wave.open(str(path), "rb") as wav_file:
        return {
            "channels": wav_file.getnchannels(),
            "sample_width_bytes": wav_file.getsampwidth(),
            "sample_rate": wav_file.getframerate(),
            "n_frames": wav_file.getnframes(),
            "compression": wav_file.getcomptype(),
        }


def infer_label(path: Path) -> str | None:
    """Infer a label from the parent directory or a sidecar annotation file."""
    parent_label = normalize_label(path.parent.name)
    if parent_label is not None:
        return parent_label
    sidecar = path.with_suffix(".txt")
    if sidecar.is_file():
        for line in sidecar.read_text(encoding="utf-8", errors="ignore").splitlines():
            label = normalize_label(line)
            if label is not None:
                return label
    return None


def load_metadata_csv(path: Path) -> dict[str, dict[str, str]]:
    """Load optional ``path,label,patient_id`` metadata for unlabeled datasets."""
    rows: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_path = (row.get("path") or "").strip()
            if not raw_path:
                continue
            rows[str(Path(raw_path).resolve())] = row
            rows.setdefault(Path(raw_path).name, row)
    return rows


def metadata_for(path: Path, metadata: dict[str, dict[str, str]]) -> dict[str, str]:
    """Return metadata matching an absolute path or a filename."""
    return metadata.get(str(path.resolve())) or metadata.get(path.name) or {}


def extract_group(path: Path, group_regex: str | None) -> str:
    """Extract a patient/group id from the filename stem."""
    if group_regex:
        match = re.search(group_regex, path.stem)
        if match and match.groups():
            return match.group(1)
    return path.stem


def _stable_label_seed(label: str) -> int:
    return zlib.crc32(label.encode("utf-8"))


def resolve_label_conflicts(
    records: list[dict[str, Any]],
    policy: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    """Detect patients/recordings with conflicting labels and apply a policy."""
    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_patient[str(record["patient_id"])].append(record)

    conflict_ids = sorted(
        patient_id
        for patient_id, rows in by_patient.items()
        if len({str(row["label"]) for row in rows}) > 1
    )
    if not conflict_ids:
        return records, [], []

    conflicts = [{"patient_id": patient_id} for patient_id in conflict_ids]
    if policy == "keep":
        for record in records:
            if str(record["patient_id"]) in conflict_ids:
                record["label_conflict"] = True
        return records, conflicts, []

    kept = [record for record in records if str(record["patient_id"]) not in conflict_ids]
    removed = [
        {
            "path": str(record["path"]),
            "reason": "label_conflict",
            "patient_id": str(record["patient_id"]),
        }
        for record in records
        if str(record["patient_id"]) in conflict_ids
    ]
    return kept, conflicts, removed


def _choose_split(
    targets: dict[str, float],
    counts: dict[str, int],
    groups_per_split: dict[str, int],
    remaining_groups: int,
) -> str:
    deficits = {split: targets[split] - counts[split] for split in targets}
    for split in ("val", "test"):
        if groups_per_split[split] == 0 and remaining_groups >= 2 and deficits[split] > 0:
            return split
    return max(deficits, key=deficits.get)


def assign_splits(
    records: list[dict[str, Any]],
    ratios: tuple[float, float, float],
    seed: int,
) -> None:
    """Assign train/val/test deterministically while keeping groups disjoint."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[str(record["patient_id"])].append(index)

    group_labels: dict[str, str] = {}
    for group, indices in groups.items():
        group_labels[group] = Counter(
            str(records[index]["label"]) for index in indices
        ).most_common(1)[0][0]

    for label in sorted(set(group_labels.values())):
        label_groups = [
            group for group, group_label in group_labels.items() if group_label == label
        ]
        rng = random.Random(seed + _stable_label_seed(label))
        rng.shuffle(label_groups)
        total = sum(len(groups[group]) for group in label_groups)
        targets = {
            "train": ratios[0] * total,
            "val": ratios[1] * total,
            "test": ratios[2] * total,
        }
        counts = {"train": 0, "val": 0, "test": 0}
        groups_per_split = {"train": 0, "val": 0, "test": 0}
        for position, group in enumerate(label_groups):
            remaining = len(label_groups) - position
            split = _choose_split(targets, counts, groups_per_split, remaining)
            for index in groups[group]:
                records[index]["split"] = split
            counts[split] += len(groups[group])
            groups_per_split[split] += 1


def build_manifest(
    sources: list[SourceSpec],
    target_sample_rate: int = 2000,
    window_duration_s: float = 2.0,
    window_hop_s: float = 1.0,
    alt_window_duration_s: float = 5.0,
    min_duration_s: float = 2.0,
    group_regex: str | None = None,
    metadata_csv: Path | None = None,
    seed: int = 42,
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    assign_split: bool = True,
    conflict_policy: str = "exclude",
) -> dict[str, Any]:
    """Discover, clean, deduplicate, and split a heterogeneous PCG corpus."""
    metadata = load_metadata_csv(metadata_csv) if metadata_csv else {}
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    duplicates: list[dict[str, str]] = []
    seen_hashes: dict[str, dict[str, Any]] = {}
    total_discovered = 0

    for source in sources:
        for path in discover_wav_files(source.path):
            total_discovered += 1
            entry = metadata_for(path, metadata)
            raw_label = entry.get("label")
            label = normalize_label(raw_label) if raw_label else infer_label(path)
            if label is None:
                skipped.append(
                    {"path": str(path), "reason": "excluded_or_unknown_label"}
                )
                continue

            try:
                header = read_wav_header(path)
            except (wave.Error, EOFError, OSError):
                skipped.append({"path": str(path), "reason": "unreadable_wav"})
                continue

            if (
                header["compression"] != "NONE"
                or header["sample_width_bytes"] != 2
                or not 1 <= header["channels"] <= 2
                or header["sample_rate"] <= 0
            ):
                skipped.append({"path": str(path), "reason": "unsupported_format"})
                continue

            duration_s = header["n_frames"] / float(header["sample_rate"])
            if duration_s < min_duration_s:
                skipped.append({"path": str(path), "reason": "too_short"})
                continue

            resampled_samples = round(duration_s * target_sample_rate)
            n_windows_2s = compute_window_count(
                resampled_samples,
                target_sample_rate,
                window_duration_s,
                window_hop_s,
            )
            n_windows_5s = compute_window_count(
                resampled_samples,
                target_sample_rate,
                alt_window_duration_s,
                window_hop_s,
            )
            if n_windows_2s <= 0:
                skipped.append(
                    {"path": str(path), "reason": "too_short_for_window"}
                )
                continue

            file_bytes = path.read_bytes()
            sha256 = hashlib.sha256(file_bytes).hexdigest()
            if sha256 in seen_hashes:
                duplicates.append(
                    {
                        "path": str(path),
                        "duplicate_of": str(seen_hashes[sha256]["path"]),
                    }
                )
                continue

            patient_id = entry.get("patient_id") or extract_group(path, group_regex)
            record = {
                "id": f"{source.name}-{path.stem}",
                "path": str(path),
                "absolute_path": str(path.resolve()),
                "source": source.name,
                "source_relative_path": (
                    str(path.relative_to(source.path))
                    if path.is_relative_to(source.path)
                    else path.name
                ),
                "label": label,
                "patient_id": patient_id,
                "recording_id": path.stem,
                "sha256": sha256,
                "size_bytes": len(file_bytes),
                "original_sample_rate": header["sample_rate"],
                "target_sample_rate": target_sample_rate,
                "channels": header["channels"],
                "sample_width_bytes": header["sample_width_bytes"],
                "duration_s": round(duration_s, 6),
                "n_windows_2s": n_windows_2s,
                "n_windows_5s": n_windows_5s,
            }
            seen_hashes[sha256] = record
            records.append(record)

    records, label_conflicts, conflict_skipped = resolve_label_conflicts(
        records, conflict_policy
    )
    skipped.extend(conflict_skipped)

    if assign_split and records:
        assign_splits(records, split_ratios, seed)

    records.sort(key=lambda item: (item["source"], item["label"], item["id"]))
    summary = {
        "total_discovered": total_discovered,
        "kept": len(records),
        "skipped": len(skipped),
        "duplicates_removed": len(duplicates),
        "label_conflicts": label_conflicts,
        "label_counts": label_counts(records),
        "source_counts": dict(Counter(record["source"] for record in records)),
        "split_counts": split_counts(records) if assign_split else {},
        "label_split_counts": {
            label: dict(
                Counter(
                    record.get("split", "unassigned")
                    for record in records
                    if record["label"] == label
                )
            )
            for label in sorted({record["label"] for record in records})
        },
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "settings": {
            "target_sample_rate": target_sample_rate,
            "window_duration_s": window_duration_s,
            "window_hop_s": window_hop_s,
            "alt_window_duration_s": alt_window_duration_s,
            "min_duration_s": min_duration_s,
            "group_regex": group_regex,
            "seed": seed,
            "split_ratios": list(split_ratios),
            "conflict_policy": conflict_policy,
        },
        "sources": [
            {"name": source.name, "path": str(source.path)} for source in sources
        ],
        "summary": summary,
        "skipped": skipped,
        "duplicates": duplicates,
        "records": records,
    }


def main() -> None:
    """CLI entry point for building the PCG manifest."""
    parser = argparse.ArgumentParser(
        description="Build a reproducible CardioAgent-Ops PCG manifest"
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        type=parse_source_spec,
        help="Named source root as NAME:PATH (repeatable)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/manifest.json"),
        help="Manifest output path",
    )
    parser.add_argument("--target-sample-rate", type=int, default=2000)
    parser.add_argument("--window-duration-s", type=float, default=2.0)
    parser.add_argument("--window-hop-s", type=float, default=1.0)
    parser.add_argument("--alt-window-duration-s", type=float, default=5.0)
    parser.add_argument("--min-duration-s", type=float, default=2.0)
    parser.add_argument("--group-regex", default=None)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-ratios", type=parse_split_ratios, default=(0.7, 0.15, 0.15))
    parser.add_argument("--no-split", action="store_true")
    parser.add_argument(
        "--conflict-policy",
        choices=("exclude", "keep"),
        default="exclude",
        help="Exclude or keep recordings whose patient id has conflicting labels",
    )
    args = parser.parse_args()

    manifest = build_manifest(
        sources=args.source,
        target_sample_rate=args.target_sample_rate,
        window_duration_s=args.window_duration_s,
        window_hop_s=args.window_hop_s,
        alt_window_duration_s=args.alt_window_duration_s,
        min_duration_s=args.min_duration_s,
        group_regex=args.group_regex,
        metadata_csv=args.metadata_csv,
        seed=args.seed,
        split_ratios=args.split_ratios,
        assign_split=not args.no_split,
        conflict_policy=args.conflict_policy,
    )
    write_json(args.output, manifest)

    summary = manifest["summary"]
    print(f"Sources: {', '.join(source.name for source in args.source)}")
    print(
        f"Discovered: {summary['total_discovered']} | kept: {summary['kept']} | "
        f"skipped: {summary['skipped']} | duplicates: {summary['duplicates_removed']}"
    )
    print(f"Labels: {summary['label_counts']}")
    if summary["split_counts"]:
        print(f"Splits: {summary['split_counts']}")
        print(f"Label x split: {summary['label_split_counts']}")
    print(f"Manifest: {args.output}")


if __name__ == "__main__":
    main()

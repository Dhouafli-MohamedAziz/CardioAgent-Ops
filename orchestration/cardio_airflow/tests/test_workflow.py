"""Offline tests for privacy-safe Airflow workflow helpers."""

import json

import pytest

from orchestration.cardio_airflow.config import WorkflowConfig
from orchestration.cardio_airflow.workflow import (
    exception_type_from_stderr,
    run_artifact_dir,
    validate_candidate,
    validate_manifest,
)


def test_workflow_config_reads_shared_feature_root(monkeypatch, tmp_path):
    feature_root = tmp_path / "feature-cache"
    monkeypatch.setenv("CARDIO_FEATURE_ROOT", str(feature_root))

    assert WorkflowConfig.from_env().feature_root == feature_root


def test_exception_type_from_stderr_excludes_sensitive_message():
    stderr = (
        "Traceback (most recent call last):\n"
        "  File '/data/private/record.wav', line 1\n"
        "torch.onnx.errors.SymbolicValueError: unsupported patient-specific detail\n"
    )

    assert exception_type_from_stderr(stderr) == "SymbolicValueError"


def test_exception_type_from_stderr_returns_unknown_without_traceback():
    assert exception_type_from_stderr("no diagnostic available") == "unknown"


def test_run_artifact_dir_is_stable_without_exposing_run_id(tmp_path):
    """Airflow run IDs must not appear in persisted artifact paths."""
    run_id = "manual__patient-reference"

    first = run_artifact_dir(tmp_path, run_id)
    second = run_artifact_dir(tmp_path, run_id)

    assert first == second
    assert run_id not in str(first)


def test_validate_manifest_returns_only_aggregate_counts(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "summary": {
                    "kept": 3,
                    "label_counts": {"normal": 2, "pathological": 1},
                },
                "records": [{"patient_id": "not-returned"}],
            }
        ),
        encoding="utf-8",
    )

    assert validate_manifest(manifest_path) == {
        "kept": 3,
        "normal": 2,
        "pathological": 1,
    }


def test_validate_manifest_rejects_missing_class(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"summary": {"kept": 2, "label_counts": {"normal": 2}}}
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="both normal and pathological"):
        validate_manifest(manifest_path)


def test_validate_candidate_requires_consistent_artifacts(tmp_path):
    candidate_dir = tmp_path / "candidate"
    candidate_dir.mkdir()
    (candidate_dir / "model.onnx").write_bytes(b"synthetic-model")
    (candidate_dir / "metadata.json").write_text(
        json.dumps({"name": "svm_rbf", "recall_pathological": 0.9}),
        encoding="utf-8",
    )
    (candidate_dir / "benchmark_report.json").write_text(
        json.dumps({"selected_model": "svm_rbf"}),
        encoding="utf-8",
    )

    assert validate_candidate(candidate_dir, "model.onnx", "metadata.json") == {
        "model_name": "svm_rbf",
        "recall_pathological": 0.9,
    }


def test_validate_candidate_rejects_mismatched_selection(tmp_path):
    candidate_dir = tmp_path / "candidate"
    candidate_dir.mkdir()
    (candidate_dir / "model.onnx").write_bytes(b"synthetic-model")
    (candidate_dir / "metadata.json").write_text(
        json.dumps({"name": "svm_rbf", "recall_pathological": 0.9}),
        encoding="utf-8",
    )
    (candidate_dir / "benchmark_report.json").write_text(
        json.dumps({"selected_model": "decision_tree"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="disagree"):
        validate_candidate(candidate_dir, "model.onnx", "metadata.json")

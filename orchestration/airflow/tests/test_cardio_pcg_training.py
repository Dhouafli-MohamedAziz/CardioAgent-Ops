"""Tests for privacy-safe Airflow subprocess progress reporting."""

import io
import logging
from pathlib import Path

import pytest
from airflow.exceptions import AirflowException

from orchestration.airflow.dags.cardio_pcg_training import _run_command, dag


def test_dag_exposes_each_real_model_stage() -> None:
    model_tasks = {
        "train_decision_tree",
        "train_svm_rbf",
        "train_custom_cnn",
        "train_resnet18_transfer",
        "train_transformer_cnn_hybrid",
    }

    assert model_tasks.issubset(dag.task_ids)
    assert dag.get_task("validate_dataset_manifest").upstream_task_ids == {
        "build_manifest"
    }
    assert dag.get_task("prepare_features").upstream_task_ids == {
        "validate_dataset_manifest"
    }
    expected_model_upstreams = {
        "train_decision_tree": {"prepare_features"},
        "train_svm_rbf": {"prepare_features", "train_decision_tree"},
        "train_custom_cnn": {"prepare_features", "train_svm_rbf"},
        "train_resnet18_transfer": {"prepare_features", "train_custom_cnn"},
        "train_transformer_cnn_hybrid": {
            "prepare_features",
            "train_resnet18_transfer",
        },
    }
    for task_id, expected_upstreams in expected_model_upstreams.items():
        assert dag.get_task(task_id).upstream_task_ids == expected_upstreams
    assert model_tasks.issubset(
        dag.get_task("select_test_export_report").upstream_task_ids
    )
    assert dag.get_task("validate_model_candidate").upstream_task_ids == {
        "select_test_export_report"
    }


class _CompletedProcess:
    def __init__(self, output: str, return_code: int) -> None:
        self.stdout = io.StringIO(output)
        self.return_code = return_code

    def wait(self) -> int:
        return self.return_code


def test_run_command_forwards_only_allowlisted_aggregate_progress(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    process = _CompletedProcess(
        "private-record-path.wav\n"
        "FEATURE_CACHE_COMPLETE train_windows=10 validation_windows=4 test_windows=4\n"
        "TRAINING_PROGRESS model=custom_cnn epoch=1 total_epochs=2 "
        "train_loss=0.4 validation_loss=0.5\n"
        "CANDIDATE_REPORT_COMPLETE model=svm_rbf report_files=8\n",
        0,
    )
    monkeypatch.setattr(
        "orchestration.airflow.dags.cardio_pcg_training.subprocess.Popen",
        lambda *args, **kwargs: process,
    )

    with caplog.at_level(logging.INFO):
        _run_command(
            ["python", "-m", "training.train_benchmark"],
            working_directory=tmp_path,
            environment={},
            stage="Audio benchmark",
        )

    assert "TRAINING_PROGRESS model=custom_cnn" in caplog.text
    assert "FEATURE_CACHE_COMPLETE train_windows=10" in caplog.text
    assert "CANDIDATE_REPORT_COMPLETE model=svm_rbf" in caplog.text
    assert "private-record-path.wav" not in caplog.text


def test_run_command_reports_only_exception_type_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    process = _CompletedProcess(
        "RuntimeError: private-record-path.wav\n",
        1,
    )
    monkeypatch.setattr(
        "orchestration.airflow.dags.cardio_pcg_training.subprocess.Popen",
        lambda *args, **kwargs: process,
    )

    with caplog.at_level(logging.ERROR), pytest.raises(
        AirflowException,
        match="Audio benchmark failed .*RuntimeError",
    ):
        _run_command(
            ["python", "-m", "training.train_benchmark"],
            working_directory=tmp_path,
            environment={},
            stage="Audio benchmark",
        )

    assert "RuntimeError" in caplog.text
    assert "private-record-path.wav" not in caplog.text

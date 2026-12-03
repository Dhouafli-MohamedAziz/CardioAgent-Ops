"""Tests for privacy-safe Airflow subprocess progress reporting."""

import io
import logging
from pathlib import Path

import pytest
from airflow.exceptions import AirflowException

from orchestration.airflow.dags.cardio_pcg_training import _run_command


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
        "TRAINING_PROGRESS model=custom_cnn epoch=1 total_epochs=2 "
        "train_loss=0.4 validation_loss=0.5\n",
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

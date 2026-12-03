"""Manual Airflow pipeline for producing a validated PCG model candidate."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

import pendulum
from airflow.exceptions import AirflowException
from airflow.sdk import dag, get_current_context, task

from orchestration.cardio_airflow.config import WorkflowConfig
from orchestration.cardio_airflow.workflow import (
    exception_type_from_stderr,
    run_artifact_dir,
    validate_candidate,
    validate_manifest,
)

logger = logging.getLogger(__name__)


def _run_command(
    command: list[str],
    *,
    working_directory: Path,
    environment: dict[str, str],
    stage: str,
) -> None:
    """Run a workflow command and forward only aggregate progress events."""
    process = subprocess.Popen(
        command,
        cwd=working_directory,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    error_type = "unknown"
    if process.stdout is None:
        process.wait()
        raise AirflowException(f"{stage} could not capture command output")

    with process.stdout:
        for line in process.stdout:
            line = line.strip()
            if line.startswith(
                (
                    "FEATURE_EXTRACTION_PROGRESS ",
                    "TRAINING_PROGRESS ",
                    "MODEL_COMPLETE ",
                    "BENCHMARK_SELECTED ",
                    "HELD_OUT_TEST_COMPLETE ",
                )
            ):
                logger.info("%s", line)
            else:
                detected_type = exception_type_from_stderr(line)
                if detected_type != "unknown":
                    error_type = detected_type

    return_code = process.wait()
    if return_code != 0:
        logger.error(
            "workflow_command_failed stage=%s exit_code=%d exception_type=%s",
            stage,
            return_code,
            error_type,
        )
        raise AirflowException(
            f"{stage} failed (exit code {return_code}; {error_type})"
        )


@dag(
    dag_id="cardio_pcg_training",
    description="Build a PCG manifest, train a benchmark, and validate a model candidate.",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["cardio", "mlops"],
)
def cardio_pcg_training():
    """Build and validate a benchmark candidate without promoting it to serving."""

    @task
    def build_manifest() -> str:
        config = WorkflowConfig.from_env()
        if not config.dataset_source.is_dir():
            raise AirflowException("Configured dataset source directory is unavailable")

        run_id = str(get_current_context()["run_id"])
        manifest_path = run_artifact_dir(config.manifest_root, run_id) / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(config.training_python),
            "-m",
            "scripts.data.build_dataset",
            "--source",
            f"{config.dataset_name}:{config.dataset_source}",
            "--output",
            str(manifest_path),
        ]
        child_environment = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", "/home/airflow"),
        }
        _run_command(
            command,
            working_directory=config.repository_root,
            environment=child_environment,
            stage="Dataset manifest build",
        )
        counts = validate_manifest(manifest_path)
        logger.info(
            "manifest_ready kept=%d normal=%d pathological=%d",
            counts["kept"],
            counts["normal"],
            counts["pathological"],
        )
        return str(manifest_path)

    @task
    def train_benchmark(manifest_path: str) -> str:
        config = WorkflowConfig.from_env()
        run_id = str(get_current_context()["run_id"])
        candidate_dir = run_artifact_dir(config.candidate_root, run_id)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        command = [
            str(config.training_python),
            "-m",
            "training.train_benchmark",
            "--manifest",
            manifest_path,
            "--tracking-uri",
            config.tracking_uri,
            "--epochs",
            str(config.training_epochs),
            "--output-dir",
            str(candidate_dir),
        ]
        if not config.use_pretrained:
            command.append("--no-pretrained")

        child_environment = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", "/home/airflow"),
            "MLFLOW_TRACKING_URI": config.tracking_uri,
            "MODEL_FILE_NAME": config.model_file_name,
            "MODEL_META_FILE_NAME": config.model_meta_file_name,
        }
        _run_command(
            command,
            working_directory=config.repository_root / "audio_engine",
            environment=child_environment,
            stage="Audio benchmark",
        )
        return str(candidate_dir)

    @task
    def validate_model_candidate(candidate_dir: str) -> None:
        config = WorkflowConfig.from_env()
        metrics = validate_candidate(
            Path(candidate_dir),
            config.model_file_name,
            config.model_meta_file_name,
        )
        logger.info(
            "candidate_valid model=%s recall_pathological=%.4f",
            metrics["model_name"],
            metrics["recall_pathological"],
        )

    manifest = build_manifest()
    candidate = train_benchmark(manifest)
    validate_model_candidate(candidate)


cardio_pcg_training()

"""Manual Airflow pipeline with visible preprocessing and model-level tasks."""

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
)
from orchestration.cardio_airflow.workflow import (
    validate_manifest as validate_manifest_file,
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
                    "FEATURE_CACHE_COMPLETE ",
                    "TRAINING_PROGRESS ",
                    "MODEL_COMPLETE ",
                    "BENCHMARK_SELECTED ",
                    "HELD_OUT_TEST_COMPLETE ",
                    "CANDIDATE_REPORT_COMPLETE ",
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
    description=(
        "Prepare shared features, train five visible model tasks, select on validation, "
        "evaluate held-out test once, and validate the exported candidate."
    ),
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["cardio", "mlops"],
)
def cardio_pcg_training():
    """Run all real benchmark stages without promoting a candidate to serving."""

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
            "MPLCONFIGDIR": os.environ["MPLCONFIGDIR"],
        }
        _run_command(
            command,
            working_directory=config.repository_root,
            environment=child_environment,
            stage="Dataset manifest build",
        )
        return str(manifest_path)

    @task
    def validate_dataset_manifest(manifest_path: str) -> str:
        counts = validate_manifest_file(Path(manifest_path))
        logger.info(
            "manifest_ready kept=%d normal=%d pathological=%d",
            counts["kept"],
            counts["normal"],
            counts["pathological"],
        )
        return str(manifest_path)

    @task
    def prepare_features(manifest_path: str) -> str:
        config = WorkflowConfig.from_env()
        run_id = str(get_current_context()["run_id"])
        feature_cache = run_artifact_dir(config.feature_root, run_id) / "features.npz"
        feature_cache.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(config.training_python),
            "-m",
            "training.staged_benchmark",
            "prepare",
            "--manifest",
            manifest_path,
            "--output",
            str(feature_cache),
        ]
        child_environment = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", "/home/airflow"),
            "MPLCONFIGDIR": os.environ["MPLCONFIGDIR"],
        }
        _run_command(
            command,
            working_directory=config.repository_root / "audio_engine",
            environment=child_environment,
            stage="Shared feature preparation",
        )
        return str(feature_cache)

    def _run_candidate_task(
        feature_cache: str,
        model_name: str,
        previous_result: str | None = None,
    ) -> str:
        if previous_result is not None and not Path(previous_result).is_file():
            raise AirflowException("The preceding model stage did not produce its result")
        config = WorkflowConfig.from_env()
        run_id = str(get_current_context()["run_id"])
        candidate_dir = run_artifact_dir(config.candidate_root, run_id)
        model_dir = candidate_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        command = [
            str(config.training_python),
            "-m",
            "training.staged_benchmark",
            "train",
            "--feature-cache",
            feature_cache,
            "--model-name",
            model_name,
            "--output-dir",
            str(model_dir),
            "--tracking-uri",
            config.tracking_uri,
            "--workflow-run-hash",
            candidate_dir.name,
            "--epochs",
            str(config.training_epochs),
        ]
        if not config.use_pretrained:
            command.append("--no-pretrained")

        child_environment = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", "/home/airflow"),
            "MLFLOW_TRACKING_URI": config.tracking_uri,
            "MPLCONFIGDIR": os.environ["MPLCONFIGDIR"],
            "MODEL_FILE_NAME": config.model_file_name,
            "MODEL_META_FILE_NAME": config.model_meta_file_name,
        }
        _run_command(
            command,
            working_directory=config.repository_root / "audio_engine",
            environment=child_environment,
            stage=f"Train {model_name}",
        )
        return str(model_dir / "model_result.json")

    @task
    def train_decision_tree(feature_cache: str) -> str:
        return _run_candidate_task(feature_cache, "decision_tree")

    @task
    def train_svm_rbf(feature_cache: str, previous_result: str) -> str:
        return _run_candidate_task(feature_cache, "svm_rbf", previous_result)

    @task
    def train_custom_cnn(feature_cache: str, previous_result: str) -> str:
        return _run_candidate_task(feature_cache, "custom_cnn", previous_result)

    @task
    def train_resnet18_transfer(feature_cache: str, previous_result: str) -> str:
        return _run_candidate_task(
            feature_cache,
            "resnet18_transfer",
            previous_result,
        )

    @task
    def train_transformer_cnn_hybrid(feature_cache: str, previous_result: str) -> str:
        return _run_candidate_task(
            feature_cache,
            "transformer_cnn_hybrid",
            previous_result,
        )

    @task
    def select_test_export_report(feature_cache: str, result_paths: list[str]) -> str:
        config = WorkflowConfig.from_env()
        run_id = str(get_current_context()["run_id"])
        candidate_dir = run_artifact_dir(config.candidate_root, run_id)
        command = [
            str(config.training_python),
            "-m",
            "training.staged_benchmark",
            "finalize",
            "--feature-cache",
            feature_cache,
            "--output-dir",
            str(candidate_dir),
            "--tracking-uri",
            config.tracking_uri,
            "--workflow-run-hash",
            candidate_dir.name,
            "--model-file-name",
            config.model_file_name,
            "--model-meta-file-name",
            config.model_meta_file_name,
        ]
        for result_path in result_paths:
            command.extend(["--result", result_path])

        child_environment = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", "/home/airflow"),
            "MLFLOW_TRACKING_URI": config.tracking_uri,
            "MPLCONFIGDIR": os.environ["MPLCONFIGDIR"],
            "MODEL_FILE_NAME": config.model_file_name,
            "MODEL_META_FILE_NAME": config.model_meta_file_name,
        }
        _run_command(
            command,
            working_directory=config.repository_root / "audio_engine",
            environment=child_environment,
            stage="Select, test, export, and report",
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

    manifest = validate_dataset_manifest(build_manifest())
    feature_cache = prepare_features(manifest)
    decision_tree_result = train_decision_tree(feature_cache)
    svm_result = train_svm_rbf(feature_cache, decision_tree_result)
    custom_cnn_result = train_custom_cnn(feature_cache, svm_result)
    resnet_result = train_resnet18_transfer(feature_cache, custom_cnn_result)
    transformer_result = train_transformer_cnn_hybrid(feature_cache, resnet_result)
    model_results = [
        decision_tree_result,
        svm_result,
        custom_cnn_result,
        resnet_result,
        transformer_result,
    ]
    candidate = select_test_export_report(feature_cache, model_results)
    validate_model_candidate(candidate)


dag = cardio_pcg_training()

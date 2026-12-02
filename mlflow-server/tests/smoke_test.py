"""MLflow Tracking Server Smoke Test.

This script logs a sample experiment run (one parameter, one metric, and one
text artifact) to the MLflow Tracking Server via HTTP, then reads all three
back using the MLflowClient to verify full end-to-end functionality including
the artifact proxy.

Usage:
    python smoke_test.py                 # Create a new run, verify, and output RUN_ID
    python smoke_test.py --verify <ID>   # Verify existing run persists across restart
"""

import argparse
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

DEFAULT_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "cardioagent-pcg-smoke-test"
PARAM_NAME = "model_type"
PARAM_VAL = "pcg_onnx_classifier"
METRIC_NAME = "val_loss"
METRIC_VAL = 0.0425
ARTIFACT_FILENAME = "smoke_artifact.txt"
ARTIFACT_CONTENT = "CardioAgent-Ops: MLflow artifact proxy verified successfully."


def wait_for_server(uri: str, max_retries: int = 15, delay_s: float = 2.0) -> None:
    """Ensure the MLflow server is reachable before attempting client operations."""
    health_url = f"{uri.rstrip('/')}/health"
    print(f"Checking MLflow server health at {health_url}...")
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    print(f"MLflow server is healthy (HTTP 200) on attempt {attempt}.")
                    return
        except Exception as exc:
            if attempt == max_retries:
                print(f"Error: MLflow server unreachable at {health_url}: {exc}")
                sys.exit(1)
            time.sleep(delay_s)


def verify_run(client: MlflowClient, run_id: str) -> None:
    """Fetch run by ID and verify parameter, metric, and artifact content."""
    print(f"\nVerifying run '{run_id}' via MlflowClient...")
    run = client.get_run(run_id)

    # 1. Verify Parameter
    retrieved_param = run.data.params.get(PARAM_NAME)
    assert retrieved_param == PARAM_VAL, (
        f"Param mismatch: expected '{PARAM_VAL}', got '{retrieved_param}'"
    )
    print(f"  [PASS] Param '{PARAM_NAME}': {retrieved_param}")

    # 2. Verify Metric
    retrieved_metric = run.data.metrics.get(METRIC_NAME)
    assert retrieved_metric is not None and abs(retrieved_metric - METRIC_VAL) < 1e-5, (
        f"Metric mismatch: expected {METRIC_VAL}, got {retrieved_metric}"
    )
    print(f"  [PASS] Metric '{METRIC_NAME}': {retrieved_metric}")

    # 3. Verify Artifact via HTTP Proxy
    download_dir = tempfile.mkdtemp(prefix="mlflow_smoke_")
    downloaded_file = client.download_artifacts(run_id, ARTIFACT_FILENAME, download_dir)
    with open(downloaded_file, "r", encoding="utf-8") as f:
        retrieved_content = f.read().strip()
    assert retrieved_content == ARTIFACT_CONTENT, (
        f"Artifact mismatch: expected '{ARTIFACT_CONTENT}', got '{retrieved_content}'"
    )
    print(f"  [PASS] Artifact '{ARTIFACT_FILENAME}': \"{retrieved_content}\"")


def main() -> None:
    parser = argparse.ArgumentParser(description="CardioAgent MLflow Server Smoke Test")
    parser.add_argument("--uri", default=DEFAULT_TRACKING_URI, help="MLflow tracking URI")
    parser.add_argument("--verify", help="Verify an existing run ID instead of creating new")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.uri)
    client = MlflowClient(tracking_uri=args.uri)

    wait_for_server(args.uri)

    if args.verify:
        verify_run(client, args.verify)
        print(f"\n[SUCCESS] Run {args.verify} verified after restart. Persistence confirmed!")
        return

    # Create and log new run
    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"Logging new run to experiment '{EXPERIMENT_NAME}'...")

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"Created run ID: {run_id}")

        # Log parameter
        mlflow.log_param(PARAM_NAME, PARAM_VAL)

        # Log metric
        mlflow.log_metric(METRIC_NAME, METRIC_VAL)

        # Log artifact using mlflow text logging (HTTP proxy)
        mlflow.log_text(ARTIFACT_CONTENT, ARTIFACT_FILENAME)

    # Verify what was logged
    verify_run(client, run_id)

    # Save run_id for post-restart verification
    last_run_file = Path(__file__).resolve().parent / ".last_run_id"
    last_run_file.write_text(run_id, encoding="utf-8")

    print(f"\n[SUCCESS] Full end-to-end smoke test passed. Run ID: {run_id}")


if __name__ == "__main__":
    main()

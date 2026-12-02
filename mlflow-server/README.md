# MLflow Tracking Server

Central experiment tracking and model registry service for CardioAgent-Ops.

- **Port**: Exposed on port `5000` (mapped to `http://localhost:5000`).
- **Storage**: Uses SQLite backend store (`/mlflow/mlflow.db`) and local artifact store (`/mlflow/artifacts`).
- **Artifact Proxy**: Enabled with `--serve-artifacts` to allow client uploads via HTTP without shared storage.
- **Volume**: Persisted via the `mlflow_data` named Docker volume mounted at `/mlflow`.
- **UI Access**: Open [http://localhost:5000](http://localhost:5000) in your web browser.
- **CLI / Client Target**: Set `MLFLOW_TRACKING_URI=http://localhost:5000` (or `http://mlflow-server:5000` inside containers).

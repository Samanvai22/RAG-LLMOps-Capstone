
from pathlib import Path

import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

MLRUNS_DIR.mkdir(exist_ok=True)

# Use a local SQLite database for experiment metadata.
mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")

EXPERIMENT_NAME = "RAG Pipeline Comparison"

mlflow.set_experiment(EXPERIMENT_NAME)


def log_pipeline_run(pipeline_name, parameters, metrics):
    """
    Log one RAG pipeline evaluation run to local MLflow.
    """

    with mlflow.start_run(run_name=pipeline_name):

        mlflow.log_param("pipeline", pipeline_name)

        for key, value in parameters.items():
            mlflow.log_param(key, value)

        for key, value in metrics.items():
            mlflow.log_metric(key, float(value))

        run_id = mlflow.active_run().info.run_id

    return run_id


if __name__ == "__main__":
    print("MLflow tracking initialized successfully.")
    print(f"Tracking database: {MLFLOW_DB}")
    print(f"Artifact directory: {MLRUNS_DIR}")
    print(f"Experiment: {EXPERIMENT_NAME}")

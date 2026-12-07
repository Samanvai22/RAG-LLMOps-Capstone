
import mlflow

from src.evaluation.experiment_tracking import (
    EXPERIMENT_NAME,
    log_pipeline_run,
)


def test_mlflow_logs_parameters_and_metrics(tmp_path):
    # Use a temporary database instead of the project's MLflow database.
    test_db = tmp_path / "test_mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{test_db.as_posix()}")
    mlflow.set_experiment(EXPERIMENT_NAME)

    run_id = log_pipeline_run(
        pipeline_name="Test RAG Pipeline",
        parameters={
            "top_k": 5,
            "model": "all-MiniLM-L6-v2",
        },
        metrics={
            "hit_at_1": 0.8,
            "hit_at_5": 1.0,
            "mrr": 0.9,
        },
    )

    assert run_id is not None

    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)

    assert run.data.params["pipeline"] == "Test RAG Pipeline"
    assert run.data.params["top_k"] == "5"
    assert run.data.params["model"] == "all-MiniLM-L6-v2"

    assert run.data.metrics["hit_at_1"] == 0.8
    assert run.data.metrics["hit_at_5"] == 1.0
    assert run.data.metrics["mrr"] == 0.9

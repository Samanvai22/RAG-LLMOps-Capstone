
from src.evaluation.metrics import calculate_pipeline_metrics
from src.evaluation.experiment_tracking import log_pipeline_run


TOTAL_QUESTIONS = 10

pipelines = [
    {
        "name": "Original RAG",
        "correct": 5,
        "partial": 2,
        "incorrect": 1,
        "abstained": 2,
        "appropriate_abstentions": 2,
        "false_abstentions": 0,
    },
    {
        "name": "Filtered RAG",
        "correct": 6,
        "partial": 2,
        "incorrect": 1,
        "abstained": 1,
    },
    {
        "name": "NLI RAG",
        "correct": 5,
        "partial": 0,
        "incorrect": 0,
        "abstained": 5,
        "appropriate_abstentions": 2,
        "false_abstentions": 3,
    },
]


for pipeline in pipelines:

    metrics = calculate_pipeline_metrics(
        total_questions=TOTAL_QUESTIONS,
        fully_correct=pipeline["correct"],
        partially_correct=pipeline["partial"],
        incorrect=pipeline["incorrect"],
        abstained=pipeline["abstained"],
    )

    if "appropriate_abstentions" in pipeline:
        metrics["appropriate_abstentions"] = (
            pipeline["appropriate_abstentions"]
        )
        metrics["false_abstentions"] = pipeline["false_abstentions"]

    parameters = {
        "evaluation_source": "Sprint 2 manually reviewed results",
        "evaluation_questions": TOTAL_QUESTIONS,
        "evaluation_type": "Human-reviewed answer quality",
    }

    run_id = log_pipeline_run(
        pipeline_name=pipeline["name"],
        parameters=parameters,
        metrics=metrics,
    )

    print(f"\nLogged: {pipeline['name']}")
    print(f"Run ID: {run_id}")
    print(f"Metrics: {metrics}")


print("\nAll three pipeline runs logged successfully.")

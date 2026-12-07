
def calculate_pipeline_metrics(
    total_questions,
    fully_correct,
    partially_correct,
    incorrect,
    abstained,
):
    """
    Calculate answer-quality metrics for a RAG pipeline.
    """

    counts = {
        "fully_correct": fully_correct,
        "partially_correct": partially_correct,
        "incorrect": incorrect,
        "abstained": abstained,
    }

    if total_questions <= 0:
        raise ValueError("Total questions must be greater than zero.")

    if any(value < 0 for value in counts.values()):
        raise ValueError("Metric counts cannot be negative.")

    if sum(counts.values()) != total_questions:
        raise ValueError(
            "The sum of answer categories must equal total questions."
        )

    answered = total_questions - abstained

    return {
        "total_questions": total_questions,
        "fully_correct": fully_correct,
        "partially_correct": partially_correct,
        "incorrect": incorrect,
        "abstained": abstained,
        "fully_correct_rate": fully_correct / total_questions,
        "answer_coverage": answered / total_questions,
        "precision_among_answered": (
            fully_correct / answered if answered else 0.0
        ),
    }

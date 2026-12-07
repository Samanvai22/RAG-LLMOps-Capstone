
import pytest

from src.evaluation.metrics import calculate_pipeline_metrics


def test_original_pipeline_metrics():
    result = calculate_pipeline_metrics(
        total_questions=10,
        fully_correct=5,
        partially_correct=2,
        incorrect=1,
        abstained=2,
    )

    assert result["fully_correct_rate"] == 0.5
    assert result["answer_coverage"] == 0.8
    assert result["precision_among_answered"] == 0.625


def test_filtered_pipeline_metrics():
    result = calculate_pipeline_metrics(
        total_questions=10,
        fully_correct=6,
        partially_correct=2,
        incorrect=1,
        abstained=1,
    )

    assert result["fully_correct_rate"] == 0.6
    assert result["answer_coverage"] == 0.9
    assert result["precision_among_answered"] == pytest.approx(
        0.6666667
    )


def test_nli_pipeline_metrics():
    result = calculate_pipeline_metrics(
        total_questions=10,
        fully_correct=5,
        partially_correct=0,
        incorrect=0,
        abstained=5,
    )

    assert result["fully_correct_rate"] == 0.5
    assert result["answer_coverage"] == 0.5
    assert result["precision_among_answered"] == 1.0


def test_zero_total_questions_is_rejected():
    with pytest.raises(ValueError):
        calculate_pipeline_metrics(0, 0, 0, 0, 0)


def test_inconsistent_counts_are_rejected():
    with pytest.raises(ValueError):
        calculate_pipeline_metrics(10, 5, 2, 1, 1)


def test_negative_counts_are_rejected():
    with pytest.raises(ValueError):
        calculate_pipeline_metrics(10, 5, 2, 1, -1)

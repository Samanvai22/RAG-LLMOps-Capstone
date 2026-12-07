from src import rag_pipeline_nli as nli


def test_relevant_subject_is_identified():
    result = nli.check_subject_relevance(
        "Was Abraham Lincoln the 16th president?",
        "Abraham Lincoln was the sixteenth president of the United States."
    )

    assert result is True


def test_unrelated_subject_is_rejected():
    result = nli.check_subject_relevance(
        "Was Abraham Lincoln the 16th president?",
        "George Washington was the first president of the United States."
    )

    assert result is False
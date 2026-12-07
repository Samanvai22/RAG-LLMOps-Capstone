from src import rag_pipeline_nli as nli


def test_empty_answer_abstains():
    result = nli.validate_answer(
        "Who was Abraham Lincoln?",
        "",
        []
    )

    assert result["decision"] == "ABSTAIN"
    assert result["claim_results"] == []


def test_initial_abstention_is_preserved():
    result = nli.validate_answer(
        "Who was Abraham Lincoln?",
        nli.ABSTENTION_MESSAGE,
        []
    )

    assert result["decision"] == "ABSTAIN"
    assert result["claim_results"] == []


def test_punctuation_only_answer_abstains():
    result = nli.validate_answer(
        "Who was Abraham Lincoln?",
        "...",
        []
    )

    assert result["decision"] == "ABSTAIN"
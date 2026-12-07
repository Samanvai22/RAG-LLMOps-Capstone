from src import rag_pipeline_nli as nli


def test_correct_positive_ordinal():
    passages = [{
        "passage_id": 278,
        "text": "Abraham Lincoln was the sixteenth president of the United States."
    }]

    result = nli.ordinal_rule_validation(
        "Was Abraham Lincoln the sixteenth president of the United States?",
        "Abraham Lincoln was the sixteenth president of the United States.",
        passages
    )

    assert result is not None
    assert result["supported"] is True
    assert result["passage_id"] == 278


def test_correct_negative_ordinal():
    passages = [{
        "passage_id": 278,
        "text": "Abraham Lincoln was the sixteenth president of the United States."
    }]

    result = nli.ordinal_rule_validation(
        "Was Abraham Lincoln the first president of the United States?",
        "Abraham Lincoln was not the first president of the United States.",
        passages
    )

    assert result is not None
    assert result["supported"] is True


def test_unsupported_positive_ordinal():
    passages = [{
        "passage_id": 278,
        "text": "Abraham Lincoln was the sixteenth president of the United States."
    }]

    result = nli.ordinal_rule_validation(
        "Was Abraham Lincoln the first president of the United States?",
        "Abraham Lincoln was the first president of the United States.",
        passages
    )

    assert result is None


def test_missing_ordinal_evidence():
    passages = [{
        "passage_id": 635,
        "text": "George Washington was the first president of the United States."
    }]

    result = nli.ordinal_rule_validation(
        "Was Abraham Lincoln the sixteenth president of the United States?",
        "Abraham Lincoln was the sixteenth president of the United States.",
        passages
    )

    assert result is None
from src import rag_pipeline_nli as nli


def test_claim_supported_above_threshold(monkeypatch):
    monkeypatch.setattr(
        nli,
        "get_nli_scores",
        lambda premise, hypothesis: {
            "entailment": 0.85,
            "contradiction": 0.05,
            "neutral": 0.10
        }
    )

    passages = [{
        "passage_id": 278,
        "text": "Abraham Lincoln was the sixteenth president."
    }]

    result = nli.validate_claim(
        "Was Abraham Lincoln the 16th president?",
        "Abraham Lincoln was the sixteenth president.",
        passages
    )

    assert result["supported"] is True
    assert result["passage_id"] == 278


def test_claim_rejected_below_threshold(monkeypatch):
    monkeypatch.setattr(
        nli,
        "get_nli_scores",
        lambda premise, hypothesis: {
            "entailment": 0.40,
            "contradiction": 0.10,
            "neutral": 0.50
        }
    )

    passages = [{
        "passage_id": 278,
        "text": "Abraham Lincoln was the sixteenth president."
    }]

    result = nli.validate_claim(
        "Was Abraham Lincoln the 16th president?",
        "Abraham Lincoln was the sixteenth president.",
        passages
    )

    assert result["supported"] is False


def test_no_relevant_evidence():
    passages = [{
        "passage_id": 635,
        "text": "George Washington was the first president."
    }]

    result = nli.validate_claim(
        "Was Abraham Lincoln the 16th president?",
        "Abraham Lincoln was the sixteenth president.",
        passages
    )

    assert result["supported"] is False
    assert result["validation_method"] == "No relevant source found"


from src.rag_pipeline_nli import validate_answer, ABSTENTION_MESSAGE


def test_supported_main_claim_is_accepted(monkeypatch):
    def fake_validate_claim(question, claim, passages):
        return {
            "supported": True,
            "source_number": 1,
            "passage_id": 278,
            "scores": {},
            "validation_method": "Mock NLI",
            "reason": "Supported by evidence."
        }

    monkeypatch.setattr(
        "src.rag_pipeline_nli.validate_claim",
        fake_validate_claim
    )

    result = validate_answer(
        "Who was the 16th president?",
        "Abraham Lincoln was the 16th president.",
        [{"text": "Abraham Lincoln was the 16th president.", "id": 278}]
    )

    assert result["decision"] == "ACCEPT"
    assert "Abraham Lincoln" in result["answer"]


def test_unsupported_additional_claim_is_removed(monkeypatch):
    def fake_validate_claim(question, claim, passages):
        if "president" in claim.lower():
            return {
                "supported": True,
                "source_number": 1,
                "passage_id": 278,
                "scores": {},
                "validation_method": "Mock NLI",
                "reason": "Supported."
            }

        return {
            "supported": False,
            "source_number": 0,
            "passage_id": None,
            "scores": {},
            "validation_method": "Mock NLI",
            "reason": "Unsupported."
        }

    monkeypatch.setattr(
        "src.rag_pipeline_nli.validate_claim",
        fake_validate_claim
    )

    result = validate_answer(
        "Who was Abraham Lincoln?",
        "Abraham Lincoln was the 16th president. He was born in Germany.",
        [{"text": "Abraham Lincoln was the 16th president.", "id": 278}]
    )

    assert result["decision"] == "ACCEPT"
    assert "16th president" in result["answer"]
    assert "born in Germany" not in result["answer"]


def test_unsupported_main_claim_causes_abstention(monkeypatch):
    def fake_validate_claim(question, claim, passages):
        return {
            "supported": False,
            "source_number": 0,
            "passage_id": None,
            "scores": {},
            "validation_method": "Mock NLI",
            "reason": "Unsupported."
        }

    monkeypatch.setattr(
        "src.rag_pipeline_nli.validate_claim",
        fake_validate_claim
    )

    result = validate_answer(
        "Who was the first president?",
        "Abraham Lincoln was the first president.",
        [{"text": "Abraham Lincoln was the 16th president.", "id": 278}]
    )

    assert result["decision"] == "ABSTAIN"
    assert result["answer"] == ABSTENTION_MESSAGE

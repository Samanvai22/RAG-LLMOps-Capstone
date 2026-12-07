from src import rag_pipeline_nli as nli


def test_single_claim():
    claims = nli.split_into_claims(
        "Abraham Lincoln was the 16th president."
    )

    assert len(claims) == 1
    assert claims[0] == "Abraham Lincoln was the 16th president."


def test_multiple_claims():
    claims = nli.split_into_claims(
        "Lincoln was the 16th president. He served during the Civil War."
    )

    assert len(claims) == 2


def test_source_labels_are_removed():
    claims = nli.split_into_claims(
        "Lincoln was the 16th president. [Source 1]"
    )

    assert "[Source 1]" not in claims[0]

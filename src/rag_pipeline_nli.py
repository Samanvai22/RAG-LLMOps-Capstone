
import chromadb
import requests
import re
import numpy as np

from sentence_transformers import SentenceTransformer, CrossEncoder


# ============================================================
# 1. CONFIGURATION
# ============================================================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"

LLM_MODEL = "qwen2.5:1.5b"

CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "rag_passages"

OLLAMA_URL = "http://localhost:11434/api/generate"

TOP_K = 5
FINAL_TOP_K = 3

ENTAILMENT_THRESHOLD = 0.70

ABSTENTION_MESSAGE = (
    "The provided documents do not contain enough "
    "information to answer this question."
)

# Common words excluded when extracting named subjects.
SUBJECT_STOPWORDS = {
    "did", "does", "do", "was", "were", "is", "are",
    "the", "a", "an", "who", "what", "when", "where",
    "why", "how", "which", "has", "have", "had"
}

ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20
}


# ============================================================
# 2. LOAD MODELS
# ============================================================

print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Loading cross-encoder reranker...")
reranker = CrossEncoder(RERANKER_MODEL)

print("Loading NLI validation model...")
nli_model = CrossEncoder(NLI_MODEL)

label_mapping = nli_model.model.config.id2label

LABEL_TO_INDEX = {
    str(label).lower(): int(index)
    for index, label in label_mapping.items()
}

required_labels = {
    "entailment",
    "neutral",
    "contradiction"
}

if not required_labels.issubset(LABEL_TO_INDEX):
    raise ValueError(
        f"Unexpected NLI label mapping: {label_mapping}"
    )

print("NLI label mapping:", LABEL_TO_INDEX)


# ============================================================
# 3. CONNECT TO CHROMADB
# ============================================================

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print("Connected to ChromaDB.")
print("Stored chunks:", collection.count())


# ============================================================
# 4. RETRIEVE RELEVANT PASSAGES
# ============================================================

def retrieve_passages(question):

    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K
    )

    passages = []

    for i in range(len(results["ids"][0])):

        passages.append({
            "chunk_id": results["ids"][0][i],
            "passage_id": results["metadatas"][0][i]["passage_id"],
            "text": results["documents"][0][i],
            "distance": results["distances"][0][i]
        })

    return passages


# ============================================================
# 5. CROSS-ENCODER RERANKING
# ============================================================

def rerank_passages(question, passages):

    if not passages:
        return []

    pairs = [
        (question, passage["text"])
        for passage in passages
    ]

    scores = reranker.predict(pairs)

    for passage, score in zip(passages, scores):
        passage["rerank_score"] = float(score)

    reranked_passages = sorted(
        passages,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_passages[:FINAL_TOP_K]


# ============================================================
# 6. PREPARE SOURCE CONTEXT
# ============================================================

def prepare_context(passages):

    context = ""

    for i, passage in enumerate(passages, start=1):

        context += (
            f"\n[Source {i} | Passage ID: "
            f"{passage['passage_id']}]\n"
            f"{passage['text']}\n"
        )

    return context


# ============================================================
# 7. OLLAMA API CALL
# ============================================================

def call_ollama(prompt):

    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    return response.json()["response"].strip()


# ============================================================
# 8. GENERATE DRAFT ANSWER
# ============================================================

def generate_draft_answer(question, context):

    prompt = f"""
You are a factual question-answering assistant.

Answer using ONLY the provided sources.

Rules:

1. Use facts explicitly supported by the sources.
2. Do not assume the question is factually correct.
3. Do not use external knowledge.
4. Do not invent names, dates, numbers or events.
5. Avoid unnecessary historical details.
6. If evidence is insufficient, abstain.
7. Cite supporting sources using [Source 1] format.
8. Keep the answer concise.
9. Do not claim that a person signed a law unless
   the source explicitly establishes this.

If evidence is insufficient, respond exactly:

{ABSTENTION_MESSAGE}

Sources:
{context}

Question:
{question}

Answer:
"""

    return call_ollama(prompt)


# ============================================================
# 9. SPLIT ANSWER INTO CLAIMS
# ============================================================

def split_into_claims(answer):

    cleaned_answer = answer.strip()

    sentences = re.split(
        r'(?<=[.!?])\s+',
        cleaned_answer
    )

    claims = []

    for sentence in sentences:

        sentence = sentence.strip()

        sentence = re.sub(
            r'\[Source\s+\d+\]',
            '',
            sentence,
            flags=re.IGNORECASE
        ).strip()

        if sentence:
            claims.append(sentence)

    return claims


# ============================================================
# 10. EXTRACT SUBJECT ANCHORS FROM QUESTION
# ============================================================

def extract_subject_anchors(question):

    # Extract consecutive capitalised words.
    matches = re.findall(
        r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
        question
    )

    anchors = []

    for match in matches:

        words = match.lower().split()

        # Remove question-opening words.
        words = [
            word for word in words
            if word not in SUBJECT_STOPWORDS
        ]

        if words:
            anchors.append(" ".join(words))

    # Remove duplicates while preserving order.
    return list(dict.fromkeys(anchors))


# ============================================================
# 11. CHECK SUBJECT RELEVANCE
# ============================================================


def check_subject_relevance(question, passage):

    anchors = extract_subject_anchors(question)
    passage_text = passage.lower()

    if not anchors:
        return True

    primary_subject = anchors[0]

    # First check the complete subject name.
    if primary_subject in passage_text:
        return True

    # Allow a distinctive last name when the
    # complete name is not present.
    subject_words = primary_subject.split()

    if len(subject_words) > 1:
        last_name = subject_words[-1]

        if len(last_name) >= 4:
            if re.search(
                r'\b' + re.escape(last_name) + r'\b',
                passage_text
            ):
                return True

    return False



# ============================================================
# 12. NLI SCORE CALCULATION
# ============================================================

def get_nli_scores(premise, hypothesis):

    logits = nli_model.predict([
        (premise, hypothesis)
    ])

    logits = np.asarray(logits)[0]

    # Convert logits to probabilities.
    exp_scores = np.exp(
        logits - np.max(logits)
    )

    probabilities = (
        exp_scores / np.sum(exp_scores)
    )

    return {
        label: float(probabilities[index])
        for label, index in LABEL_TO_INDEX.items()
    }



# ============================================================
# 13. ORDINAL LOGICAL VALIDATION
# ============================================================

def ordinal_rule_validation(question, claim, passages):

    # Match questions such as:
    # Was Abraham Lincoln the first President of the United States?
    # Was Abraham Lincoln the sixteenth President of the United States?

    ordinal_pattern = "|".join(
        sorted(ORDINALS.keys(), key=len, reverse=True)
    )

    question_match = re.search(
        rf"\bwas\s+(.+?)\s+the\s+({ordinal_pattern})\s+(.+?)[?!.]*$",
        question.strip(),
        flags=re.IGNORECASE
    )

    if not question_match:
        return None

    subject = question_match.group(1).strip().lower()
    question_ordinal = question_match.group(2).strip().lower()
    role = question_match.group(3).strip().lower()

    expected_number = ORDINALS[question_ordinal]

    claim_lower = claim.lower()

    print("\nDEBUG - ORDINAL RULE")
    print("Extracted subject:", subject)
    print("Question ordinal:", question_ordinal)
    print("Extracted role:", role)

    # Apply ordinal validation only when the claim itself
    # contains the subject, role and ordinal being evaluated.

    if subject not in claim_lower or role not in claim_lower:
        print("Claim does not contain the required subject or role.")
        return None

    if question_ordinal not in claim_lower:
        print("Question ordinal not found in claim.")
        return None

    # Determine whether the claim expresses a negative answer.
    is_negative = bool(
        re.search(r"\b(no|not|never)\b", claim_lower)
    )

    for source_number, passage in enumerate(passages, start=1):

        passage_text = passage["text"].lower()

        # The same subject must appear in the evidence.
        if subject not in passage_text:
            continue

        for ordinal, actual_number in ORDINALS.items():

            evidence_pattern = (
                r"\b" + re.escape(ordinal)
                + r"\s+" + re.escape(role) + r"\b"
            )

            if not re.search(evidence_pattern, passage_text):
                continue

            # Negative answer:
            # Lincoln was NOT the first president because
            # the evidence identifies him as the sixteenth.
            #
            # Positive answer:
            # The evidence must identify him with the same ordinal.

            if is_negative:
                supported = actual_number != expected_number
            else:
                supported = actual_number == expected_number

            if supported:

                print("Ordinal evidence found:", ordinal)
                print("Supporting passage:", passage["passage_id"])

                return {
                    "supported": True,
                    "source_number": source_number,
                    "passage_id": passage["passage_id"],
                    "reason": (
                        f"The source identifies {subject} as the "
                        f"{ordinal} {role}. This supports the claim."
                    )
                }

    print("No matching ordinal evidence found.")
    return None




# ============================================================
# 14. VALIDATE ONE CLAIM AGAINST ALL SOURCES
# ============================================================

def validate_claim(question, claim, passages):

    best_result = None

    for source_number, passage in enumerate(
        passages,
        start=1
    ):

        relevant = check_subject_relevance(
            question,
            passage["text"]
        )

        if not relevant:

            print(
                f"Passage {passage['passage_id']} "
                f"| Excluded: subject not found"
            )

            continue

        scores = get_nli_scores(
            passage["text"],
            claim
        )

        print(
            f"Passage {passage['passage_id']} | "
            f"Entailment: {scores['entailment']:.4f} | "
            f"Contradiction: {scores['contradiction']:.4f} | "
            f"Neutral: {scores['neutral']:.4f}"
        )

        result = {
            "source_number": source_number,
            "passage_id": passage["passage_id"],
            "scores": scores
        }

        if (
            best_result is None
            or scores["entailment"]
            > best_result["scores"]["entailment"]
        ):
            best_result = result

    if best_result is None:

        return {
            "supported": False,
            "source_number": None,
            "passage_id": None,
            "scores": {},
            "validation_method": "No relevant source found"
        }

    supported = (
        best_result["scores"]["entailment"]
        >= ENTAILMENT_THRESHOLD
    )

    return {
        "supported": supported,
        "source_number": best_result["source_number"],
        "passage_id": best_result["passage_id"],
        "scores": best_result["scores"],
        "validation_method": "NLI"
    }


# ============================================================
# 15. VALIDATE COMPLETE ANSWER
# ============================================================

def validate_answer(question, draft_answer, passages):

    if not draft_answer:

        return {
            "decision": "ABSTAIN",
            "answer": ABSTENTION_MESSAGE,
            "reason": "The draft answer is empty.",
            "claim_results": []
        }

    if ABSTENTION_MESSAGE.lower() in draft_answer.lower():

        return {
            "decision": "ABSTAIN",
            "answer": ABSTENTION_MESSAGE,
            "reason": "The initial generation abstained.",
            "claim_results": []
        }

    claims = split_into_claims(draft_answer)

    if not claims:

        return {
            "decision": "ABSTAIN",
            "answer": ABSTENTION_MESSAGE,
            "reason": "No claims were extracted.",
            "claim_results": []
        }

    claim_results = []

    for index, claim in enumerate(claims):

        # First try deterministic ordinal validation.
        ordinal_result = ordinal_rule_validation(
            question,
            claim,
            passages
        )

        if ordinal_result is not None:

            result = {
                "claim": claim,
                "is_main_claim": index == 0,
                "supported": ordinal_result["supported"],
                "source_number": ordinal_result["source_number"],
                "passage_id": ordinal_result["passage_id"],
                "scores": {},
                "validation_method": "Ordinal rule",
                "reason": ordinal_result["reason"]
            }

        else:

            nli_result = validate_claim(
                question,
                claim,
                passages
            )

            result = {
                "claim": claim,
                "is_main_claim": index == 0,
                **nli_result,
                "reason": ""
            }

        claim_results.append(result)

    # The first sentence is treated as the main answer.
    main_claim = claim_results[0]

    if not main_claim["supported"]:

        return {
            "decision": "ABSTAIN",
            "answer": ABSTENTION_MESSAGE,
            "reason": (
                "The main claim could not be established "
                "using relevant retrieved evidence."
            ),
            "claim_results": claim_results
        }

    # Keep only claims supported by the evidence.
    supported_sentences = []

    for result in claim_results:

        if result["supported"]:

            source_number = result["source_number"]

            supported_sentences.append(
                f"{result['claim']} [Source {source_number}]"
            )

    final_answer = " ".join(
        supported_sentences
    )

    return {
        "decision": "ACCEPT",
        "answer": final_answer,
        "reason": (
            "The main answer was supported by relevant "
            "evidence. Unsupported additional claims "
            "were removed."
        ),
        "claim_results": claim_results
    }


# ============================================================
# 16. COMPLETE HYBRID RAG PIPELINE
# ============================================================

def run_nli_pipeline(question):

    retrieved_passages = retrieve_passages(
        question
    )

    if not retrieved_passages:

        return {
            "answer": ABSTENTION_MESSAGE,
            "draft_answer": "",
            "validation": "ABSTAIN",
            "reason": "No passages retrieved.",
            "passages": [],
            "claim_results": []
        }

    selected_passages = rerank_passages(
        question,
        retrieved_passages
    )

    if not selected_passages:

        return {
            "answer": ABSTENTION_MESSAGE,
            "draft_answer": "",
            "validation": "ABSTAIN",
            "reason": "No passages selected after reranking.",
            "passages": [],
            "claim_results": []
        }

    context = prepare_context(
        selected_passages
    )

    draft_answer = generate_draft_answer(
        question,
        context
    )

    validation = validate_answer(
        question,
        draft_answer,
        selected_passages
    )

    return {
        "answer": validation["answer"],
        "draft_answer": draft_answer,
        "validation": validation["decision"],
        "reason": validation["reason"],
        "passages": selected_passages,
        "claim_results": validation["claim_results"]
    }


# ============================================================
# 17. MAIN APPLICATION
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("RAG QUESTION-ANSWERING SYSTEM")
    print("HYBRID NLI VALIDATED VERSION")
    print("=" * 60)

    question = input(
        "\nEnter your question: "
    ).strip()

    if not question:

        print("Please enter a valid question.")
        return

    print("\nRetrieving and reranking passages...")

    try:

        result = run_nli_pipeline(question)

    except requests.RequestException as error:

        print("\nOllama API error:", error)
        return

    except Exception as error:

        print("\nPipeline error:", error)
        return

    print("\n" + "=" * 60)
    print("INITIAL DRAFT ANSWER")
    print("=" * 60)

    print(
        result["draft_answer"]
        or "No draft generated."
    )

    print("\n" + "=" * 60)
    print("HYBRID CLAIM VALIDATION")
    print("=" * 60)

    for item in result["claim_results"]:

        print("\nClaim:", item["claim"])
        print("Main claim:", item["is_main_claim"])
        print("Supported:", item["supported"])
        print("Validation method:", item["validation_method"])

        if item["scores"]:

            print(
                "NLI scores:",
                {
                    key: round(value, 4)
                    for key, value in item["scores"].items()
                }
            )

        if item["passage_id"] is not None:

            print(
                "Supporting passage:",
                item["passage_id"]
            )

            print(
                "Source number:",
                item["source_number"]
            )

        if item["reason"]:

            print("Reason:", item["reason"])

    print("\n" + "=" * 60)
    print("VALIDATION RESULT")
    print("=" * 60)

    print("Decision:", result["validation"])
    print("Reason:", result["reason"])

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)

    print(result["answer"])

    print("\n" + "=" * 60)
    print("SELECTED SOURCES")
    print("=" * 60)

    for i, passage in enumerate(
        result["passages"],
        start=1
    ):

        print(f"\n[Source {i}]")
        print("Passage ID:", passage["passage_id"])
        print("Chunk ID:", passage["chunk_id"])

        print(
            "Original distance:",
            round(passage["distance"], 4)
        )

        print(
            "Reranking score:",
            round(passage["rerank_score"], 4)
        )

        print("Text:", passage["text"])
        print("-" * 60)


if __name__ == "__main__":
    main()

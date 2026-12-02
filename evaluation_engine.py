import re
from collections import Counter


def clean_text(text):
    """
    Convert text to lowercase and extract words.
    """

    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )


def calculate_citation_coverage(answer):
    """
    Calculate the percentage of sentences
    containing a page citation.
    """

    sentences = re.split(
        r"[.!?]+",
        answer
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    if not sentences:
        return 0.0

    cited_sentences = 0

    for sentence in sentences:

        if re.search(
            r"\[Page\s+\d+\]",
            sentence,
            re.IGNORECASE
        ):
            cited_sentences += 1

    coverage = (
        cited_sentences / len(sentences)
    ) * 100

    return round(coverage, 2)


def calculate_context_overlap(answer, context):
    """
    Estimate lexical overlap between the answer
    and retrieved context.

    This is a simple heuristic, not a true
    hallucination detector.
    """

    answer_words = clean_text(answer)
    context_words = clean_text(context)

    if not answer_words or not context_words:
        return 0.0

    context_word_set = set(context_words)

    matched_words = sum(
        1
        for word in answer_words
        if word in context_word_set
    )

    score = (
        matched_words / len(answer_words)
    ) * 100

    return round(score, 2)


def evaluate_answer(answer, retrieved_chunks):
    """
    Evaluate citation coverage and word overlap
    using retrieved document passages.
    """

    if not answer.strip():
        return {
            "citation_coverage": 0.0,
            "context_overlap": 0.0,
            "retrieved_passages": len(retrieved_chunks)
        }

    context = "\n".join(
        chunk["text"]
        for chunk in retrieved_chunks
    )

    citation_coverage = calculate_citation_coverage(
        answer
    )

    context_overlap = calculate_context_overlap(
        answer,
        context
    )

    return {
        "citation_coverage": citation_coverage,
        "context_overlap": context_overlap,
        "retrieved_passages": len(retrieved_chunks)
    }
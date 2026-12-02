from sentence_transformers import SentenceTransformer
import numpy as np


# Load the embedding model once
_model = None


def get_embedding_model():
    global _model

    if _model is None:
        _model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    return _model


def create_embeddings(texts):
    """
    Convert a list of text chunks into numerical vectors.
    """

    if not texts:
        return np.array([])

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


def search_similar_chunks(
    question,
    chunks,
    embeddings,
    top_k=3
):
    """
    Find the most relevant chunks for a question.
    """

    if not chunks or len(embeddings) == 0:
        return []

    model = get_embedding_model()

    question_embedding = model.encode(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    scores = np.dot(
        embeddings,
        question_embedding
    )

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "score": float(scores[index])
        })

    return results
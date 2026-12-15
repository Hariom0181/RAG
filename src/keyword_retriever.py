
import re
from rank_bm25 import BM25Okapi

from src.db import collection


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "has", "have", "how", "in", "is", "it", "of", "on", "or",
    "that", "the", "there", "this", "to", "was", "what", "when", "where",
    "which", "who", "why", "will", "with",
}


def tokenize(text):
    """Convert text into lowercase word tokens, dropping common stopwords."""
    tokens = re.findall(r"\b\w+\b", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def retrieve_keyword_documents(question, top_k=3):
    """Retrieve document chunks using BM25 keyword ranking."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    # Retrieve all stored documents and metadata.
    records = collection.get(
        include=["documents", "metadatas"]
    )

    documents = records["documents"] or []
    metadatas = records["metadatas"] or []
    ids = records["ids"]

    if not documents:
        return []

    # Tokenize all document chunks.
    tokenized_documents = [
        tokenize(document) for document in documents
    ]

    # Build the BM25 index.
    bm25 = BM25Okapi(tokenized_documents)

    # Tokenize the user's question.
    tokenized_question = tokenize(question)

    if not tokenized_question:
        return []

    # Calculate relevance scores.
    scores = bm25.get_scores(tokenized_question)

    # Rank documents by descending BM25 score.
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    # Return the top-k results.
    results = []

    for index in ranked_indices[:top_k]:
        if scores[index] <= 0:
            break  # no keyword overlap: don't pollute the fusion
        results.append({
            "id" : ids[index],
            "document": documents[index],
            "metadata": metadatas[index],
            "score": float(scores[index])
        })

    return results

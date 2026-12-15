
from src.db import collection
from src.embedding_generator import model  # single shared embedding model


def retrieve_documents(question, top_k=3):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    total_records = collection.count()

    if total_records == 0:
        return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

    top_k = min(top_k, total_records)

    question_embedding = model.encode(question, convert_to_numpy=True)

    return collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )


if __name__ == "__main__":

    question = "How does PDF text extraction work across multiple pages?"
    results = retrieve_documents(question, top_k=3)

    print("\n========== RETRIEVAL RESULTS ==========")
    for i in range(len(results["ids"][0])):
        print(f"\nResult {i + 1}")
        print("ID:", results["ids"][0][i])
        print("Document:", results["documents"][0][i])
        print("Metadata:", results["metadatas"][0][i])
        print("Distance:", results["distances"][0][i])

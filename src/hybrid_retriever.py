
from src.retriever import retrieve_documents
from src.keyword_retriever import retrieve_keyword_documents


def retrieve_hybrid_documents(
    question,
    top_k=3,
    candidate_k=10,
    rank_constant=60
):

    # Retrieve results from both methods.
    semantic_results = retrieve_documents(
    question,
    top_k=candidate_k
)

    keyword_results = retrieve_keyword_documents(
    question,
    top_k=candidate_k
)

    # Store combined results using unique chunk IDs.
    combined_results = {}

    # Process semantic search results.
    if semantic_results and semantic_results.get("ids"):

        semantic_ids = semantic_results["ids"][0]
        semantic_docs = semantic_results["documents"][0]
        semantic_metadata = semantic_results["metadatas"][0]

        for rank, chunk_id in enumerate(semantic_ids, start=1):

            combined_results[chunk_id] = {
                "id": chunk_id,
                "document": semantic_docs[rank - 1],
                "metadata": semantic_metadata[rank - 1],
                "semantic_rank": rank,
                "keyword_rank": None,
                "rrf_score": 1 / (rank_constant + rank)
            }

    # Process BM25 results.
    for rank, result in enumerate(keyword_results, start=1):

        chunk_id = result["id"]

        if chunk_id in combined_results:

            combined_results[chunk_id]["keyword_rank"] = rank

            combined_results[chunk_id]["rrf_score"] += (
                1 / (rank_constant + rank)
            )

        else:

            combined_results[chunk_id] = {
                "id": chunk_id,
                "document": result["document"],
                "metadata": result["metadata"],
                "semantic_rank": None,
                "keyword_rank": rank,
                "rrf_score": 1 / (rank_constant + rank)
            }

    # Sort chunks by combined RRF score.
    ranked_results = sorted(
        combined_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return ranked_results[:top_k]

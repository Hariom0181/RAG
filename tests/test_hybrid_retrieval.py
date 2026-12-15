
from src.hybrid_retriever import retrieve_hybrid_documents

question = "What career opportunities are available after completing a diploma?"

results = retrieve_hybrid_documents(
    question,
    top_k=3,
    candidate_k=10
)

print("\n========== HYBRID RETRIEVAL RESULTS ==========")

print("Question:", question)

for i, result in enumerate(results, start=1):

    print(f"\nResult {i}")

    print("ID:", result["id"])
    print("File:", result["metadata"]["filename"])
    print("Page:", result["metadata"]["page_number"])
    print("Chunk:", result["metadata"]["chunk_index"])

    print("Semantic Rank:", result["semantic_rank"])
    print("Keyword Rank:", result["keyword_rank"])
    print("RRF Score:", result["rrf_score"])

    print("\nContent:")
    print(result["document"])

    print("-" * 60)

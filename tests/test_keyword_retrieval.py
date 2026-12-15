
from src.keyword_retriever import retrieve_keyword_documents

question = "How many years are there in diploma?"

results = retrieve_keyword_documents(question, top_k=3)

print("\n========== BM25 KEYWORD RETRIEVAL ==========")

print("Question:", question)

for i, result in enumerate(results, start=1):

    print(f"\nResult {i}")

    print("Filename:", result["metadata"]["filename"])
    print("Page:", result["metadata"]["page_number"])
    print("BM25 Score:", result["score"])

    print("Content:")
    print(result["document"])

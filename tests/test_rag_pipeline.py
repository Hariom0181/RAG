
from src.rag_pipeline import answer_question

question = "who is prime minister of india?"

result = answer_question(question, top_k=3, candidate_k=10)

print("\n========== RAG PIPELINE RESULT ==========")

print("\nQuestion:")
print(question)

print("\nAnswer:")
print(result["answer"])

print("\nSources:")

for source in result["sources"]:
    print(
        f"File: {source['filename']} | "
        f"Page: {source['page_number']}"
    )

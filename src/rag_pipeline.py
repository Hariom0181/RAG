
from src.hybrid_retriever import retrieve_hybrid_documents
from src.llm import generate_answer


def answer_question(question, top_k=3, candidate_k=10):

    results = retrieve_hybrid_documents(
        question,
        top_k=top_k,
        candidate_k=candidate_k
    )

    if not results:
        return {
            "answer": "No documents are available for answering this question.",
            "sources": []
        }

    context_parts = []
    sources = []

    for result in results:

        document = result["document"]
        metadata = result["metadata"]

        source = metadata.get("filename", "Unknown source")
        page = metadata.get("page_number", "Unknown")

        source_info = {
            "filename": source,
            "page_number": page
        }

        if source_info not in sources:
            sources.append(source_info)

        part = f"""
Source: {source}
Page: {page}

Content:
{document}
"""

        context_parts.append(part)

    context = "\n\n".join(context_parts)

    answer = generate_answer(question, context)

    # Don't show sources when the model says the documents have no answer.
    if "not available in the provided documents" in (answer or "").lower():
        sources = []

    return {
        "answer": answer or "The model returned no answer.",
        "sources": sources
    }

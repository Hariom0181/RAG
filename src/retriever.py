
import chromadb
from sentence_transformers import SentenceTransformer


# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to ChromaDB
client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = client.get_collection(
    name="rag_documents"
)



def retrieve_documents(question, top_k=3):

    # Step 1: Validate question
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    # Step 2: Validate top_k
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    # Step 3: Check collection
    total_records = collection.count()

    if total_records == 0:
        return []

    # Step 4: Prevent requesting more records than available
    top_k = min(top_k, total_records)

    # Step 5: Generate question embedding
    question_embedding = model.encode(
        question,
        convert_to_numpy=True
    )

    # Step 6: Search ChromaDB
    results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=top_k
    )
    
    # Step 7: Return results
    return results

# Test the function
if __name__ == "__main__":

    question = "How does PDF text extraction work across multiple pages?"

    results = retrieve_documents(question, top_k=3)
    documents = results["documents"][0]

    context = "\n\n".join(documents)

    print("\nCombined Context:\n")
    print(context)

    print("\n========== RETRIEVAL RESULTS ==========")

    for i in range(len(results["ids"][0])):

        print(f"\nResult {i + 1}")
        print("ID:", results["ids"][0][i])
        print("Document:", results["documents"][0][i])
        print("Metadata:", results["metadatas"][0][i])
        print("Distance:", results["distances"][0][i])

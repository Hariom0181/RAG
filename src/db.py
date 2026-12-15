"""Shared ChromaDB client and collection (created automatically if missing)."""

from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "rag_documents"

client = chromadb.PersistentClient(path=str(DB_PATH))

# Cosine distance suits all-MiniLM-L6-v2. Ignored if the collection already exists.
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)

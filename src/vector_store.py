
import hashlib
import chromadb

from src.config import CHROMA_DIR, COLLECTION_NAME


# 1. Connect to the persistent database
client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

# 2. Create the collection on first run
collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


def delete_document(filename):
    """Remove every stored chunk of one document."""

    collection.delete(where={"filename": filename})


def add_chunks(chunks, embeddings):

    if not chunks:
        raise ValueError("No chunks provided.")

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must be equal."
        )

    # 3. Group chunks by filename
    documents = {}

    for index, chunk in enumerate(chunks):
        filename = chunk["filename"]
        documents.setdefault(filename, []).append(
            (index, chunk)
        )

    # 4. Generate a document ID for each PDF
    document_ids = {}

    for filename, items in documents.items():

        sorted_items = sorted(
            items,
            key=lambda item: (
                item[1]["page_number"],
                item[1]["chunk_index"]
            )
        )

        document_content = "\n".join(
            item[1]["text"] for item in sorted_items
        )

        unique_content = filename + "\n" + document_content

        document_id = hashlib.sha256(
            unique_content.encode("utf-8")
        ).hexdigest()

        document_ids[filename] = document_id

    # 5. Prepare IDs, documents, embeddings and metadata
    ids = []
    texts = []
    embedding_vectors = []
    metadatas = []

    for index, chunk in enumerate(chunks):

        filename = chunk["filename"]
        document_id = document_ids[filename]

        chunk_id = (
            f"{document_id}_"
            f"{chunk['page_number']}_"
            f"{chunk['chunk_index']}"
        )

        ids.append(chunk_id)
        texts.append(chunk["text"])
        embedding_vectors.append(embeddings[index].tolist())

        metadatas.append({
            "filename": filename,
            "document_id": document_id,
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"]
        })

    # 6. Remove chunks left over from older versions of these files
    new_ids = set(ids)

    for filename in documents:
        old_ids = collection.get(
            where={"filename": filename},
            include=[]
        )["ids"]

        stale_ids = [i for i in old_ids if i not in new_ids]

        if stale_ids:
            collection.delete(ids=stale_ids)

    # Find IDs that already exist
    existing_records = collection.get(
        ids=ids,
        include=[]
    )

    existing_ids = set(existing_records["ids"])

    # 7. Keep only records that are not already stored
    new_records = [
        index for index, record_id in enumerate(ids)
        if record_id not in existing_ids
    ]

    # 8. Insert new records
    if new_records:

        collection.add(
            ids=[ids[i] for i in new_records],
            documents=[texts[i] for i in new_records],
            embeddings=[embedding_vectors[i] for i in new_records],
            metadatas=[metadatas[i] for i in new_records]
        )

    inserted_count = len(new_records)
    skipped_count = len(ids) - inserted_count

    return {
        "inserted": inserted_count,
        "skipped": skipped_count,
        "total_records": collection.count()
    }

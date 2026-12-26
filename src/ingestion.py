from pathlib import Path

from src.config import RAW_DIR
from src.document_loader import load_pdf
from src.text_preprocessor import remove_repeated_headers_footers
from src.text_chunker import chunk_document_by_tokens
from src.embedding_generator import generate_embeddings, model
from src.vector_store import add_chunks


# Chunking configuration
CHUNK_SIZE = 220
CHUNK_OVERLAP = 40


def discover_pdfs(input_dir=RAW_DIR):

    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Directory not found: {input_dir}"
        )

    return sorted(input_dir.glob("*.pdf"))


def ingest_pdf(pdf_path):
    """
    Index one PDF. A file with the same name as an earlier
    one replaces it.
    """

    pdf_path = Path(pdf_path)

    document_data = load_pdf(pdf_path)

    cleaned_pages = remove_repeated_headers_footers(
        document_data["pages"]
    )

    chunks = chunk_document_by_tokens(
        document_data={
            "filename": document_data["filename"],
            "pages": cleaned_pages
        },
        tokenizer=model.tokenizer,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )

    if not chunks:
        raise ValueError(
            f"No readable text found in {pdf_path.name}."
        )

    embeddings = generate_embeddings(
        [chunk["text"] for chunk in chunks]
    )

    return add_chunks(chunks, embeddings)


if __name__ == "__main__":

    pdf_files = discover_pdfs()

    if not pdf_files:
        raise FileNotFoundError("No PDF files found.")

    for pdf_path in pdf_files:

        print("\nProcessing:", pdf_path.name)

        try:
            print(ingest_pdf(pdf_path))
        except ValueError as error:
            print("SKIPPED:", error)

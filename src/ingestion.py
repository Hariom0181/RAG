
from pathlib import Path

from src.document_loader import load_pdf
from src.text_preprocessor import remove_repeated_headers_footers
from src.text_chunker import chunk_document_by_tokens
from src.embedding_generator import generate_embeddings, model
from src.vector_store import add_chunks


# Chunking configuration
CHUNK_SIZE = 220
CHUNK_OVERLAP = 40


def discover_pdfs(input_dir="data/raw"):

    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Directory not found: {input_dir}"
        )

    pdf_files = sorted(input_dir.glob("*.pdf"))

    return pdf_files


def run_ingestion(input_dir="data/raw"):
    """Load, clean, chunk, embed and store every PDF in input_dir."""

    pdf_files = discover_pdfs(input_dir)

    print("Total PDF files found:", len(pdf_files))

    if not pdf_files:
        raise FileNotFoundError("No PDF files found.")

    all_chunks = []

    tokenizer = model.tokenizer

    # ==========================================
    # PDF LOADING, PREPROCESSING AND CHUNKING
    # ==========================================

    for pdf_path in pdf_files:

        print("\nProcessing:", pdf_path.name)

        # Step 1: Load PDF
        document_data = load_pdf(pdf_path)

        # Step 2: Remove repeated headers and footers
        cleaned_pages = remove_repeated_headers_footers(
            document_data["pages"]
        )

        cleaned_document = {
            "filename": document_data["filename"],
            "pages": cleaned_pages
        }

        # Step 3: Generate token-aware chunks
        chunks = chunk_document_by_tokens(
            document_data=cleaned_document,
            tokenizer=tokenizer,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP
        )

        all_chunks.extend(chunks)

        print("Pages extracted:", document_data["total_pages"])
        print("Chunks generated:", len(chunks))

    if not all_chunks:
        raise ValueError("No chunks generated from the PDF files.")

    print("\n========== CHUNKING SUMMARY ==========")
    print("Total chunks generated:", len(all_chunks))

    # ==========================================
    # TOKEN LIMIT VALIDATION
    # ==========================================

    print("\n========== VALIDATING CHUNK TOKEN COUNTS ==========")

    max_tokens = model.max_seq_length

    for index, chunk in enumerate(all_chunks):

        token_count = len(
            tokenizer.encode(
                chunk["text"],
                add_special_tokens=True
            )
        )

        if token_count > max_tokens:
            raise ValueError(
                f"Chunk exceeds token limit: "
                f"{chunk['filename']}, "
                f"page {chunk['page_number']}, "
                f"chunk {chunk['chunk_index']}, "
                f"tokens {token_count}"
            )

    print("All chunks are within the model token limit.")
    print("Maximum allowed tokens:", max_tokens)

    # ==========================================
    # EMBEDDING GENERATION
    # ==========================================

    print("\n========== GENERATING EMBEDDINGS ==========")

    texts = [chunk["text"] for chunk in all_chunks]

    embeddings = generate_embeddings(texts)

    print("\nEmbeddings generated successfully!")
    print("Total embeddings:", len(embeddings))
    print("Embedding shape:", embeddings.shape)

    # ==========================================
    # CHROMADB INSERTION
    # ==========================================

    print("\n========== INSERTING INTO CHROMADB ==========")

    result = add_chunks(all_chunks, embeddings)

    print("New records inserted:", result["inserted"])
    print("Existing records skipped:", result["skipped"])
    print("Total records in collection:", result["total_records"])

    return result


if __name__ == "__main__":
    run_ingestion()

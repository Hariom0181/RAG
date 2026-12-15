
def chunk_text(text, chunk_size=500, overlap=50):

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    words = text.split()

    chunks = []

    step_size = chunk_size - overlap

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk_words = words[start:end]

        chunk = " ".join(chunk_words)

        chunks.append(chunk)

        start += step_size

    return chunks


def chunk_document(document_data, chunk_size=500, overlap=50):

    all_chunks = []

    for page in document_data["pages"]:

        page_chunks = chunk_text(
            page["text"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_index, chunk in enumerate(page_chunks, start=1):

            all_chunks.append({
                "filename": document_data["filename"],
                "page_number": page["page_number"],
                "chunk_index": chunk_index,
                "text": chunk
            })

    return all_chunks


if __name__ == "__main__":

    import json

    with open("data/processed/sample.json", "r", encoding="utf-8") as file:
        document_data = json.load(file)

    all_chunks = chunk_document(document_data)

    print("Filename:", document_data["filename"])
    print("Total chunks:", len(all_chunks))

    for chunk in all_chunks:
        print(
            f"Page: {chunk['page_number']} | "
            f"Chunk: {chunk['chunk_index']} | "
            f"Words: {len(chunk['text'].split())}"
        )



def chunk_text_by_tokens(
    text,
    tokenizer,
    chunk_size=220,
    overlap=40
):
    """
    Split text into chunks based on the model tokenizer.
    """

    if not isinstance(text, str):
        raise ValueError("Text must be a string.")

    if not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    # Convert text into token IDs without special tokens
    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    chunks = []

    step = chunk_size - overlap

    # Divide token IDs into overlapping chunks
    for start in range(0, len(token_ids), step):

        end = start + chunk_size

        chunk_token_ids = token_ids[start:end]

        # Convert token IDs back into readable text
        chunk_text = tokenizer.decode(
            chunk_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )

        if chunk_text.strip():
            chunks.append(chunk_text)

        if end >= len(token_ids):
            break

    return chunks


def chunk_document_by_tokens(
    document_data,
    tokenizer,
    chunk_size=220,
    overlap=40
):
    """
    Create token-aware chunks for every page of a PDF.
    """

    chunks = []

    for page in document_data["pages"]:

        page_chunks = chunk_text_by_tokens(
            text=page["text"],
            tokenizer=tokenizer,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_index, chunk in enumerate(page_chunks):

            chunks.append({
                "filename": document_data["filename"],
                "page_number": page["page_number"],
                "chunk_index": chunk_index + 1,
                "text": chunk
            })

    return chunks

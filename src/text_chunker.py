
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

    # Find where each token sits in the original text
    offsets = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        verbose=False
    )["offset_mapping"]

    chunks = []

    step = chunk_size - overlap

    # Cut the ORIGINAL text at token boundaries, so dates,
    # capital letters and table rows stay as written
    for start in range(0, len(offsets), step):

        window = offsets[start:start + chunk_size]

        piece = text[window[0][0]:window[-1][1]].strip()

        if piece:
            chunks.append(piece)

        if start + chunk_size >= len(offsets):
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

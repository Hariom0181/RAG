
from sentence_transformers import SentenceTransformer


# Load the embedding model once
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(texts):

    if not isinstance(texts, list) or not texts:
        raise ValueError("texts must be a non-empty list.")

    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("Every item in texts must be a non-empty string.")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    return embeddings

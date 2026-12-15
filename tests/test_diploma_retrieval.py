
import numpy as np
from src.retriever import model

question1 = "What information is provided in the diploma document?"
question2 = "How many years are there in diploma?"

embedding1 = model.encode(question1, convert_to_numpy=True)
embedding2 = model.encode(question2, convert_to_numpy=True)

print("Embedding 1 shape:", embedding1.shape)
print("Embedding 2 shape:", embedding2.shape)

print("Are embeddings identical:",
      np.array_equal(embedding1, embedding2))

print("Cosine similarity:",
      np.dot(embedding1, embedding2) /
      (np.linalg.norm(embedding1) * np.linalg.norm(embedding2)))

print("Euclidean difference:",
      np.linalg.norm(embedding1 - embedding2))

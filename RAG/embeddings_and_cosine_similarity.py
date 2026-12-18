from google.genai import errors, types
import numpy as np
from config import MODEL, client
#learning embeddings
documents = [
    "This backpack is comfortable for long journeys and frequent travel.",
    "This bag has ergonomic shoulder straps and is suitable for travelling.",
    "This backpack has a padded laptop compartment for office use.",
    "This product is a lightweight everyday backpack.",
    "I enjoy eating pizza and watching movies."
]
response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=documents
)

for embedding in response.embeddings:
    print(embedding.values[:10])
for i, embedding in enumerate(response.embeddings):
    print(f"Document {i + 1}: {len(embedding.values)} dimensions")



embeddings = [embedding.values for embedding in response.embeddings]

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)

    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

for i, embedding in enumerate(embeddings):
    similarity = cosine_similarity(embeddings[0], embedding)

    print(f"Document 1 vs Document {i + 1}: {similarity:.4f}")

import json
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

DATABASE_DIR = Path(__file__).resolve().parent
STORE_FILE = DATABASE_DIR / "resume_vectors.json"


def save_vectors(chunks, embeddings, metadata):
    """Save resume chunks, embeddings and metadata locally."""

    records = []

    for index, chunk in enumerate(chunks):
        records.append({
            "id": index,
            "text": chunk,
            "embedding": embeddings[index].tolist(),
            "metadata": metadata[index]
        })

    with open(STORE_FILE, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4)

    print("Resume vectors saved successfully!")
    print("Total chunks stored:", len(records))


def search_vectors(query_embedding, top_k=3):
    """Find the most similar stored resume chunks."""

    if not STORE_FILE.exists():
        raise FileNotFoundError(
            "Vector store not found. Save resume vectors first."
        )

    with open(STORE_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not records:
        print("No resume chunks found.")
        return []

    stored_embeddings = np.array([
        record["embedding"] for record in records
    ])

    query_embedding = np.array(query_embedding).reshape(1, -1)

    scores = cosine_similarity(
        query_embedding,
        stored_embeddings
    )[0]

    ranked_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in ranked_indices:
        results.append({
            "text": records[index]["text"],
            "score": float(scores[index]),
            "metadata": records[index]["metadata"]
        })

    return results

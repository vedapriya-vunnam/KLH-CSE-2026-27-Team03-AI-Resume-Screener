
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]

retrieval_path = project_root / "phase-2-retrieval" / "retrieval"
sys.path.insert(0, str(retrieval_path))

from embeddings import generate_embeddings
from vector_store import search_vectors


# Load the Python Developer job description
job_file = (
    project_root
    / "phase-2-retrieval"
    / "data"
    / "job_descriptions"
    / "python_developer.txt"
)

with open(job_file, "r", encoding="utf-8") as file:
    job_description = file.read()


# Generate the job description embedding
print("\nGenerating job description embedding...")

query_embedding = generate_embeddings([job_description])[0]


# Search for the most relevant resume chunks
print("\nSEARCH RESULTS")
print("==============================")

results = search_vectors(query_embedding, top_k=3)

for rank, result in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print("Resume:", result["metadata"]["resume_file"])
    print("Chunk:", result["metadata"]["chunk_number"])
    print("Similarity Score:", round(result["score"], 4))
    print("Matching Text:")
    print(result["text"])

print("\nVECTOR SEARCH COMPLETED!")

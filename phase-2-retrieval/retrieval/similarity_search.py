
import sys
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. FIND PROJECT FOLDERS
# ==========================================

project_root = Path(__file__).resolve().parents[2]

retrieval_path = project_root / "phase-2-retrieval" / "retrieval"
ingestion_path = project_root / "phase-2-retrieval" / "ingestion"

sys.path.insert(0, str(retrieval_path))
sys.path.insert(0, str(ingestion_path))


# ==========================================
# 2. IMPORT REQUIRED FUNCTIONS
# ==========================================

from chunking import split_into_chunks
from embeddings import generate_embeddings
from resume_processor import process_resume


# ==========================================
# 3. LOAD JOB DESCRIPTION
# ==========================================

job_path = (
    project_root
    / "phase-2-retrieval"
    / "data"
    / "job_descriptions"
    / "python_developer.txt"
)

if not job_path.exists():
    raise FileNotFoundError("Job description file not found!")

job_description = job_path.read_text(encoding="utf-8")

print("\nJOB DESCRIPTION LOADED SUCCESSFULLY")


# ==========================================
# 4. GENERATE JOB DESCRIPTION EMBEDDING
# ==========================================

job_embedding = generate_embeddings([job_description])

print("Job description embedding generated successfully.")


# ==========================================
# 5. FIND RESUME FILES
# ==========================================

resume_folder = (
    project_root
    / "phase-2-retrieval"
    / "data"
    / "resumes"
)

resume_files = sorted(resume_folder.glob("*.pdf"))
resume_files += sorted(resume_folder.glob("*.docx"))

if not resume_files:
    raise FileNotFoundError("No resume files found!")

print("\nTotal resumes found:", len(resume_files))


# ==========================================
# 6. CALCULATE SIMILARITY SCORES
# ==========================================

results = []

for resume_file in resume_files:

    print("\nProcessing:", resume_file.name)

    resume_text = process_resume(str(resume_file))

    chunks = split_into_chunks(
        resume_text,
        chunk_size=100,
        overlap=20
    )

    if not chunks:
        print("No text found in this resume.")
        continue

    chunk_embeddings = generate_embeddings(chunks)

    scores = cosine_similarity(
        job_embedding,
        chunk_embeddings
    )[0]

    best_index = scores.argmax()
    best_score = float(scores[best_index])

    results.append({
        "resume": resume_file.name,
        "similarity": best_score,
        "best_content": chunks[best_index]
    })


# ==========================================
# 7. SORT RESUMES BY SIMILARITY
# ==========================================

results.sort(
    key=lambda item: item["similarity"],
    reverse=True
)


# ==========================================
# 8. DISPLAY FINAL RANKING
# ==========================================

print("\n")
print("=" * 50)
print("        SMART RESUME SCREENING")
print("           RESUME RANKING")
print("=" * 50)

for rank, result in enumerate(results, start=1):

    print(f"\nRANK: {rank}")
    print("RESUME:", result["resume"])
    print("SIMILARITY SCORE:", round(result["similarity"], 4))

    print("\nBEST MATCHING CONTENT:")
    print(result["best_content"])

    print("-" * 50)


# ==========================================
# 9. COMPLETION MESSAGE
# ==========================================

print("\nTOTAL RESUMES PROCESSED:", len(results))
print("RANKED RETRIEVAL COMPLETED SUCCESSFULLY!")

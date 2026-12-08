
import sys
from pathlib import Path

# Find the project folders
project_root = Path(__file__).resolve().parents[2]

retrieval_path = project_root / "phase-2-retrieval" / "retrieval"
ingestion_path = project_root / "phase-2-retrieval" / "ingestion"

sys.path.insert(0, str(retrieval_path))
sys.path.insert(0, str(ingestion_path))

# Import existing project functions
from chunking import split_into_chunks
from embeddings import generate_embeddings
from resume_processor import process_resume

from vector_store import save_vectors


# Resume folder
resume_folder = project_root / "phase-2-retrieval" / "data" / "resumes"

all_chunks = []
all_metadata = []

# Read PDF and DOCX resumes
resume_files = list(resume_folder.glob("*.pdf"))
resume_files += list(resume_folder.glob("*.docx"))

for resume_file in resume_files:

    print("\nProcessing:", resume_file.name)

    resume_text = process_resume(str(resume_file))

    chunks = split_into_chunks(
        resume_text,
        chunk_size=100,
        overlap=20
    )

    for index, chunk in enumerate(chunks):
        all_chunks.append(chunk)

        all_metadata.append({
            "resume_file": resume_file.name,
            "chunk_number": index + 1
        })

# Generate embeddings
if not all_chunks:
    raise ValueError("No PDF or DOCX resumes found!")

print("\nGenerating embeddings...")

embeddings = generate_embeddings(all_chunks)

# Save everything
save_vectors(
    all_chunks,
    embeddings,
    all_metadata
)

print("\nVECTOR STORE BUILD COMPLETED!")

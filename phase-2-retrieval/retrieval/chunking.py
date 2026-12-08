
import sys
from pathlib import Path

# Allow importing files from ingestion folder
project_root = Path(__file__).resolve().parents[2]
ingestion_path = project_root / "phase-2-retrieval" / "ingestion"

sys.path.insert(0, str(ingestion_path))

from resume_processor import process_resume


def split_into_chunks(text, chunk_size=100, overlap=20):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = words[start:end]

        chunks.append(" ".join(chunk))

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":

    resume_path = (
       "phase-2-retrieval/data/resumes/sample_resume.docx"
    )

    resume_text = process_resume(resume_path)

    chunks = split_into_chunks(
        resume_text,
        chunk_size=20,
        overlap=5
    )

    print("\nRESUME CHUNKS:")
    print("--------------")

    for index, chunk in enumerate(chunks):

        print(f"\nChunk {index + 1}:")
        print(chunk)

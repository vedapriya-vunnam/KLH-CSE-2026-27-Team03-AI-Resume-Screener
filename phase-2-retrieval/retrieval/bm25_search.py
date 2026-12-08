
import re
from pathlib import Path
from rank_bm25 import BM25Okapi

# Find project folder
project_root = Path(__file__).resolve().parents[2]

# Resume folder
resume_folder = (
    project_root
    / "phase-2-retrieval"
    / "data"
    / "resumes"
)

# Read job description
job_path = (
    project_root
    / "phase-2-retrieval"
    / "data"
    / "job_descriptions"
    / "python_developer.txt"
)

job_description = job_path.read_text(encoding="utf-8")


# Simple text tokenizer
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


# Read PDF and DOCX resumes
import sys

ingestion_path = project_root / "phase-2-retrieval" / "ingestion"
sys.path.insert(0, str(ingestion_path))

from resume_processor import process_resume


resume_files = list(resume_folder.glob("*.pdf"))
resume_files += list(resume_folder.glob("*.docx"))

resume_texts = []
resume_names = []

for resume_file in resume_files:
    text = process_resume(str(resume_file))
    resume_texts.append(text)
    resume_names.append(resume_file.name)


# Tokenize resumes
tokenized_resumes = [
    tokenize(text) for text in resume_texts
]

# Create BM25 search model
bm25 = BM25Okapi(tokenized_resumes)

# Tokenize job description
job_tokens = tokenize(job_description)

# Calculate BM25 scores
scores = bm25.get_scores(job_tokens)


# Display results
print("\nBM25 RESUME SEARCH RESULTS")
print("==========================")

ranked_results = sorted(
    zip(resume_names, scores),
    key=lambda item: item[1],
    reverse=True
)

for rank, (name, score) in enumerate(ranked_results, start=1):
    print(f"\nRank {rank}: {name}")
    print("BM25 Score:", round(float(score), 4))

print("\nBM25 SEARCH COMPLETED")

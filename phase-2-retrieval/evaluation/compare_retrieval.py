
import sys
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------------------
# 1. FIND PROJECT FOLDERS
# -----------------------------------------

project_root = Path(__file__).resolve().parents[2]

retrieval_path = project_root / "phase-2-retrieval" / "retrieval"
ingestion_path = project_root / "phase-2-retrieval" / "ingestion"

sys.path.insert(0, str(retrieval_path))
sys.path.insert(0, str(ingestion_path))


# Import project functions
from embeddings import generate_embeddings
from chunking import split_into_chunks
from resume_processor import process_resume


# -----------------------------------------
# 2. LOAD JOB DESCRIPTION
# -----------------------------------------

job_path = (
    project_root
    / "phase-2-retrieval"
    / "data"
    / "job_descriptions"
    / "python_developer.txt"
)

job_description = job_path.read_text(encoding="utf-8")


# -----------------------------------------
# 3. LOAD RELEVANT RESUMES
# -----------------------------------------

evaluation_path = (
    project_root
    / "phase-2-retrieval"
    / "evaluation"
    / "relevant_resumes.json"
)

with open(evaluation_path, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)

relevant_resumes = evaluation_data[
    "python_developer"
]["relevant_resumes"]


# -----------------------------------------
# 4. LOAD RESUMES
# -----------------------------------------

resume_folder = (
    project_root
    / "phase-2-retrieval"
    / "data"
    / "resumes"
)

resume_files = sorted(resume_folder.glob("*.pdf"))
resume_files += sorted(resume_folder.glob("*.docx"))

if not resume_files:
    raise FileNotFoundError("No PDF or DOCX resumes found.")

resume_names = []
resume_texts = []

for resume_file in resume_files:
    resume_names.append(resume_file.name)
    resume_texts.append(process_resume(str(resume_file)))


# -----------------------------------------
# 5. DENSE RETRIEVAL
# -----------------------------------------

job_embedding = generate_embeddings([job_description])

dense_results = []

for name, resume_text in zip(resume_names, resume_texts):

    chunks = split_into_chunks(
        resume_text,
        chunk_size=100,
        overlap=20
    )

    if not chunks:
        continue

    chunk_embeddings = generate_embeddings(chunks)

    scores = cosine_similarity(
        job_embedding,
        chunk_embeddings
    )[0]

    best_score = float(scores.max())

    dense_results.append((name, best_score))


dense_results.sort(
    key=lambda item: item[1],
    reverse=True
)

dense_ranking = [name for name, score in dense_results]


# -----------------------------------------
# 6. BM25 RETRIEVAL
# -----------------------------------------

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


tokenized_resumes = [
    tokenize(text) for text in resume_texts
]

bm25 = BM25Okapi(tokenized_resumes)

job_tokens = tokenize(job_description)

bm25_scores = bm25.get_scores(job_tokens)

bm25_results = list(zip(resume_names, bm25_scores))

bm25_results.sort(
    key=lambda item: item[1],
    reverse=True
)

bm25_ranking = [name for name, score in bm25_results]


# -----------------------------------------
# 7. EVALUATION METRICS
# -----------------------------------------

def calculate_hit_rate(results, relevant, k):

    for resume in results[:k]:
        if resume in relevant:
            return 1.0

    return 0.0


def calculate_mrr(results, relevant):

    for rank, resume in enumerate(results, start=1):
        if resume in relevant:
            return 1.0 / rank

    return 0.0


def display_evaluation(method_name, ranking):

    print("\n", method_name)
    print("-" * 35)

    print("Ranking:")

    for rank, resume in enumerate(ranking, start=1):
        print(f"{rank}. {resume}")

    print("Hit Rate@1:",
          calculate_hit_rate(ranking, relevant_resumes, 1))

    print("Hit Rate@2:",
          calculate_hit_rate(ranking, relevant_resumes, 2))

    print("MRR:",
          round(calculate_mrr(ranking, relevant_resumes), 4))


# -----------------------------------------
# 8. DISPLAY COMPARISON
# -----------------------------------------

print("\nRETRIEVAL METHOD COMPARISON")
print("============================")

import csv

dense_hit1 = calculate_hit_rate(dense_ranking, relevant_resumes, 1)
dense_hit2 = calculate_hit_rate(dense_ranking, relevant_resumes, 2)
dense_mrr = calculate_mrr(dense_ranking, relevant_resumes)

bm25_hit1 = calculate_hit_rate(bm25_ranking, relevant_resumes, 1)
bm25_hit2 = calculate_hit_rate(bm25_ranking, relevant_resumes, 2)
bm25_mrr = calculate_mrr(bm25_ranking, relevant_resumes)

display_evaluation("DENSE RETRIEVAL", dense_ranking)
display_evaluation("BM25 RETRIEVAL", bm25_ranking)

csv_path = Path(__file__).parent / "retrieval_comparison.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Method",
        "Hit Rate@1",
        "Hit Rate@2",
        "MRR"
    ])

    writer.writerow(["Dense Retrieval", dense_hit1, dense_hit2, dense_mrr])
    writer.writerow(["BM25", bm25_hit1, bm25_hit2, bm25_mrr])

print("\nCSV SAVED:", csv_path)
print("COMPARISON COMPLETED")

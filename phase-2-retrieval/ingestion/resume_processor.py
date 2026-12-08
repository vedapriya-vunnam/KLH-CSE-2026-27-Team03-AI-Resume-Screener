
from pathlib import Path

from pdf_parser import extract_text_from_pdf
from docx_parser import extract_text_from_docx
from text_cleaner import clean_text


def process_resume(file_path):

    file_path = Path(file_path)

    # Check whether the file exists
    if not file_path.exists():
        raise FileNotFoundError("Resume file not found!")

    # Extract text based on file type
    if file_path.suffix.lower() == ".pdf":

        extracted_text = extract_text_from_pdf(str(file_path))

    elif file_path.suffix.lower() == ".docx":

        extracted_text = extract_text_from_docx(str(file_path))

    else:
        raise ValueError("Only PDF and DOCX files are supported.")

    # Clean extracted text
    cleaned_text = clean_text(extracted_text)

    return cleaned_text


if __name__ == "__main__":

    resume_path = "phase-2-retrieval/data/resumes/sample_resume.docx"

    result = process_resume(resume_path)

    print("\nPROCESSED RESUME:")
    print("-----------------")
    print(result)


from docx import Document


def extract_text_from_docx(file_path):

    document = Document(file_path)

    extracted_text = ""

    for paragraph in document.paragraphs:

        if paragraph.text.strip():
            extracted_text += paragraph.text + "\n"

    return extracted_text


if __name__ == "__main__":

    docx_path = "phase-2-retrieval/data/resumes/sample_resume.docx"

    text = extract_text_from_docx(docx_path)

    print("\nEXTRACTED WORD RESUME TEXT:")
    print("---------------------------")
    print(text)

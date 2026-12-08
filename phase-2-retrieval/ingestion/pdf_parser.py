
from pypdf import PdfReader


def extract_text_from_pdf(file_path):

    # Open the PDF
    reader = PdfReader(file_path)

    # Store extracted text
    extracted_text = ""

    # Read every page
    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            extracted_text += page_text + "\n"

    return extracted_text


# Main program
if __name__ == "__main__":

    pdf_path = "phase-2-retrieval/data/resumes/sample_resume.pdf"

    text = extract_text_from_pdf(pdf_path)

    print("\nEXTRACTED RESUME TEXT:")
    print("----------------------")
    print(text)

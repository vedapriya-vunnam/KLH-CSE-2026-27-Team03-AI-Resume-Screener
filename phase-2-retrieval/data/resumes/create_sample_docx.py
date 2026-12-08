
from docx import Document

# Create a Word document
document = Document()

document.add_heading("RESUME", 0)

document.add_paragraph("Name: Candidate B")
document.add_paragraph("Education: B.Tech Information Technology")

document.add_heading("Technical Skills", level=1)
document.add_paragraph("Python, HTML, CSS, JavaScript, React")

document.add_heading("Projects", level=1)
document.add_paragraph("1. E-commerce Website")
document.add_paragraph("2. Portfolio Website")

document.add_paragraph("Experience: 1 year")

# Save the Word document
document.save(
    "phase-2-retrieval/data/resumes/sample_resume.docx"
)

print("Sample Word resume created successfully!")


from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

pdf_path = "phase-2-retrieval/data/resumes/sample_resume.pdf"

c = canvas.Canvas(pdf_path, pagesize=A4)

width, height = A4

resume_text = [
    "RESUME",
    "",
    "Name: Candidate A",
    "Education: B.Tech Computer Science",
    "",
    "Technical Skills:",
    "Python, Java, SQL, Machine Learning",
    "",
    "Projects:",
    "1. Student Performance Prediction",
    "2. Library Management System",
    "",
    "Experience: 2 years"
]

y = height - 80

for line in resume_text:
    c.drawString(70, y, line)
    y -= 25

c.save()

print("Sample resume PDF created successfully!")
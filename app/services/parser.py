from PyPDF2 import PdfReader
from docx import Document

def extract_text(file):
    if file.filename.endswith(".pdf"):
        reader = PdfReader(file.file)
        return " ".join([page.extract_text() for page in reader.pages])

    elif file.filename.endswith(".docx"):
        doc = Document(file.file)
        return " ".join([p.text for p in doc.paragraphs])

    else:
        return ""

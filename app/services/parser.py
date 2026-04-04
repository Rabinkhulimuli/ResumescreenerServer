from io import BytesIO

from PyPDF2 import PdfReader
from docx import Document


def _extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text)

    text = " ".join(pages).strip()
    if text:
        return text

    try:
        import fitz  # PyMuPDF
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    ocr_pages = []
    document = fitz.open(stream=file_bytes, filetype="pdf")
    for page_index in range(len(document)):
        page = document[page_index]
        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        image_bytes = pixmap.tobytes("png")
        page_image = Image.open(BytesIO(image_bytes))
        page_text = pytesseract.image_to_string(page_image)
        if page_text.strip():
            ocr_pages.append(page_text)

    document.close()
    return " ".join(ocr_pages).strip()


def extract_text(file):
    file_bytes = file.file.read()
    file.file.seek(0)

    if file.filename.endswith(".pdf"):
        return _extract_pdf_text(file_bytes)

    if file.filename.endswith(".docx"):
        doc = Document(BytesIO(file_bytes))
        return " ".join([p.text for p in doc.paragraphs])

    return ""

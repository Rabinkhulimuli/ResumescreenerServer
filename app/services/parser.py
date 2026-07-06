from io import BytesIO
import logging
import os
from pathlib import Path

from PyPDF2 import PdfReader
from docx import Document
from fastapi import UploadFile


logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))


def _validate_upload(file: UploadFile, file_bytes: bytes) -> None:
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        raise ValueError("Only PDF and DOCX resumes are supported")

    if len(file_bytes) == 0:
        raise ValueError("Uploaded file is empty")

    if len(file_bytes) > MAX_UPLOAD_BYTES:
        size_mb = MAX_UPLOAD_BYTES / (1024 * 1024)
        raise ValueError(f"File {filename} exceeds the {size_mb:.0f} MB upload limit")


def _extract_pdf_text(file_bytes: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError("Invalid PDF file") from exc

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
        logger.warning("OCR dependencies are not available; skipping PDF OCR fallback")
        return ""

    ocr_pages = []
    try:
        document = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError("Invalid or corrupted PDF file") from exc

    try:
        for page_index in range(len(document)):
            page = document[page_index]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image_bytes = pixmap.tobytes("png")
            page_image = Image.open(BytesIO(image_bytes))
            page_text = pytesseract.image_to_string(page_image)
            if page_text.strip():
                ocr_pages.append(page_text)
    finally:
        document.close()

    return " ".join(ocr_pages).strip()


def extract_text(file):
    file_bytes = file.file.read()
    file.file.seek(0)

    _validate_upload(file, file_bytes)

    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf_text(file_bytes)

    if suffix == ".docx":
        try:
            doc = Document(BytesIO(file_bytes))
        except Exception as exc:
            raise ValueError("Invalid DOCX file") from exc

        return " ".join([p.text for p in doc.paragraphs])

    raise ValueError("Only PDF and DOCX resumes are supported")

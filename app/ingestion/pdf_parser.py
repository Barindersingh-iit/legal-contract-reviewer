import pdfplumber
from pdf2image import convert_from_path
import pytesseract
from typing import List, Dict

def extract_pages_from_pdf(pdf_path: str) -> List[Dict]:
    """
    Extracts text page-by-page using pdfplumber.
    Falls back to Tesseract OCR if a page appears to be scanned (empty text).
    """
    pages_data = []

    with pdfplumber.open(pdf_path) as pdf:
        for idx, page in enumerate(pdf.pages, start=1):
            text = (page.extract_text() or "").strip()

            
            if len(text) < 30:
                try:
                    images = convert_from_path(pdf_path, first_page=idx, last_page=idx)
                    if images:
                        text = pytesseract.image_to_string(images[0]).strip()
                except Exception as e:
                    print(f"[OCR Warning] Page {idx} OCR failed: {e}")

            if text:
                pages_data.append({"page": idx, "text": text})

    return pages_data

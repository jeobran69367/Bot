import io
import os
from typing import List
import pdfplumber
from PIL import Image
import pytesseract


def extract_text_from_pdf(path: str) -> str:
    """Extrait le texte d'un PDF en utilisant pdfplumber. Renvoie une chaîne."""
    text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
    return "\n".join(text)


def ocr_pdf(path: str) -> str:
    """Fait de l'OCR page par page en convertissant en image (utile pour PDFs scannés).
    Ceci est basique — pour de meilleurs résultats, extraire images vectorielles, ajuster dpi, etc."""
    text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            # Render page to PIL image
            pil_image = page.to_image(resolution=300).original
            page_text = pytesseract.image_to_string(pil_image, lang='eng+fra')
            text.append(page_text)
    return "\n".join(text)


def extract_text_bytes(file_bytes: bytes, use_ocr: bool = False) -> str:
    """Extrait texte depuis bytes d'un PDF (upload Streamlit).
    Si use_ocr=True, utilise OCR.
    """
    with io.BytesIO(file_bytes) as f:
        f.seek(0)
        if use_ocr:
            return ocr_pdf(f)
        else:
            # pdfplumber can open a file-like object
            text = []
            with pdfplumber.open(f) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text.append(page_text)
            return "\n".join(text)
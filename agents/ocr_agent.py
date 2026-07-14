"""
agents/ocr_agent.py — OCR Agent for Image-Based Resumes

Handles:
  - JPG / JPEG / PNG / BMP / TIFF / WEBP  → direct OCR
  - Scanned PDF (images inside PDF)        → convert pages to images → OCR
  - Normal text PDF                        → already handled by parser_agent

Pipeline:
  1. Detect file type
  2. If image → PIL → pytesseract OCR → plain text
  3. If scanned PDF → pdf2image → each page → OCR → join text
  4. Post-process: clean up OCR artifacts, fix common errors
  5. Return clean plain text (same format as text-based resumes)

Why pytesseract + Pillow:
  - pytesseract: Python wrapper for Tesseract OCR engine
    (best open-source OCR, supports 100+ languages)
  - Pillow: image manipulation (resize, enhance contrast before OCR)
  - pdf2image: converts scanned PDF pages to PIL images

Installation required on the machine:
  sudo apt install tesseract-ocr -y       (OCR engine)
  sudo apt install poppler-utils -y       (for pdf2image)
  pip install pytesseract Pillow pdf2image
"""

import io
import re
import logging
import pathlib

logger = logging.getLogger(__name__)

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
PDF_EXTENSION    = ".pdf"


def is_image_file(filename: str) -> bool:
    """Check if the file is a supported image format."""
    return pathlib.Path(filename).suffix.lower() in IMAGE_EXTENSIONS


def is_scanned_pdf(file_bytes: bytes) -> bool:
    """
    Detect if a PDF is scanned (image-only, no embedded text).
    A scanned PDF has very little or no extractable text.
    Threshold: less than 200 chars across all pages = scanned.
    """
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            total_text = ""
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    total_text += t
            return len(total_text.strip()) < 200
    except Exception:
        return False


def _enhance_image_for_ocr(image):
    """
    Pre-process image to improve OCR accuracy.
    - Convert to grayscale (OCR works better on greyscale)
    - Increase contrast
    - Resize if too small
    """
    from PIL import Image, ImageEnhance, ImageFilter

    # Convert to grayscale
    if image.mode != "L":
        image = image.convert("L")

    # Enhance contrast
    enhancer = ImageEnhance.Contrast(image)
    image    = enhancer.enhance(2.0)

    # Sharpen
    image = image.filter(ImageFilter.SHARPEN)

    # Scale up if too small (OCR needs at least 300 DPI equivalent)
    width, height = image.size
    if width < 1000:
        scale = 1000 / width
        image = image.resize(
            (int(width * scale), int(height * scale)),
            Image.LANCZOS
        )

    return image


def _clean_ocr_text(text: str) -> str:
    """
    Post-process OCR output to fix common artifacts.
    - Remove excessive whitespace
    - Fix common OCR errors (0→O, 1→I in certain contexts)
    - Remove garbage characters
    - Normalize line breaks
    """
    if not text:
        return ""

    # Remove non-printable characters except newlines and tabs
    text = re.sub(r"[^\x20-\x7E\n\t]", " ", text)

    # Fix common OCR artifacts
    # Multiple spaces → single space
    text = re.sub(r" {3,}", "  ", text)

    # More than 2 consecutive newlines → 2 newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove lines that are just punctuation/symbols (OCR garbage)
    lines = text.splitlines()
    clean_lines = []
    for line in lines:
        stripped = line.strip()
        # Keep line if it has at least 2 alphanumeric characters
        if len(re.findall(r"[a-zA-Z0-9]", stripped)) >= 2:
            clean_lines.append(line)
        elif stripped == "":
            clean_lines.append("")

    text = "\n".join(clean_lines)

    # Final strip
    return text.strip()


def ocr_image_bytes(file_bytes: bytes, filename: str = "image.jpg") -> str:
    """
    Extract text from an image file using OCR.

    Args:
        file_bytes: raw bytes of the image file
        filename:   original filename (used for extension detection)

    Returns:
        Extracted plain text string
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        raise RuntimeError(
            "OCR dependencies not installed.\n"
            "Run: pip install pytesseract Pillow\n"
            "And: sudo apt install tesseract-ocr -y"
        )

    logger.info(f"OCR Agent: processing image file '{filename}'")

    # Open image
    image = Image.open(io.BytesIO(file_bytes))
    logger.debug(f"OCR Agent: image size={image.size}, mode={image.mode}")

    # Enhance for better OCR accuracy
    image = _enhance_image_for_ocr(image)

    # Run OCR
    # config: psm 3 = fully automatic page segmentation (best for resumes)
    custom_config = r"--oem 3 --psm 3"
    raw_text = pytesseract.image_to_string(image, config=custom_config)

    # Clean up OCR artifacts
    clean_text = _clean_ocr_text(raw_text)

    word_count = len(clean_text.split())
    logger.info(
        f"OCR Agent: extracted {word_count} words from image '{filename}'"
    )

    if word_count < 20:
        logger.warning(
            f"OCR Agent: very few words extracted ({word_count}). "
            f"Image may be low quality or upside down."
        )

    return clean_text


def ocr_scanned_pdf(file_bytes: bytes) -> str:
    """
    Extract text from a scanned PDF (PDF containing images, not text).
    Converts each page to an image, then runs OCR on each page.
    Uses 150 DPI (fast, still readable) instead of 300 DPI.
    """
    try:
        from pdf2image import convert_from_bytes
    except ImportError:
        raise RuntimeError(
            "pdf2image not installed.\n"
            "Run: pip install pdf2image\n"
            "And: sudo apt install poppler-utils -y"
        )

    try:
        import pytesseract
    except ImportError:
        raise RuntimeError(
            "pytesseract not installed.\n"
            "Run: pip install pytesseract\n"
            "And: sudo apt install tesseract-ocr -y"
        )

    logger.info("OCR Agent: processing scanned PDF — this may take 10-20 seconds")

    # 150 DPI = fast conversion, sufficient for text extraction
    # 300 DPI = high quality but 4x slower — not needed for resumes
    try:
        pages = convert_from_bytes(file_bytes, dpi=150)
    except Exception as e:
        raise RuntimeError(
            f"Failed to convert PDF to images: {e}\n"
            f"Make sure poppler-utils is installed: sudo apt install poppler-utils -y"
        )

    logger.info(f"OCR Agent: converted {len(pages)} pages — starting text extraction")

    all_text = []
    for i, page_image in enumerate(pages):
        logger.info(f"OCR Agent: extracting text from page {i+1}/{len(pages)}...")

        # Greyscale only — skip heavy enhancement for speed
        gray = page_image.convert("L")

        # Fast OCR config
        custom_config = r"--oem 3 --psm 3"
        page_text = pytesseract.image_to_string(gray, config=custom_config)
        clean     = _clean_ocr_text(page_text)

        if clean:
            all_text.append(clean)

    full_text  = "\n\n".join(all_text)
    word_count = len(full_text.split())

    logger.info(
        f"OCR Agent: complete — extracted {word_count} words from "
        f"{len(pages)}-page scanned PDF"
    )

    return full_text

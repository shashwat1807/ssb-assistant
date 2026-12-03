from pathlib import Path
import re
from pdf2image import convert_from_path
import pytesseract
from .config import settings

def ocr_pdf(pdf_path: str, date: str, force: bool = False) -> list[dict]:
    """OCR each page once; cache page text under ocr/<date>/page_NNN.txt."""
    pdf = Path(pdf_path)
    if not pdf.exists():
        raise FileNotFoundError(pdf)
    out_dir = settings.resolve(Path("ocr") / date)
    out_dir.mkdir(parents=True, exist_ok=True)
    images = convert_from_path(str(pdf), dpi=settings.ocr_dpi)
    results = []
    for page_num, image in enumerate(images, start=1):
        target = out_dir / f"page_{page_num:03d}.txt"
        if target.exists() and not force:
            text = target.read_text(errors="ignore")
        else:
            text = pytesseract.image_to_string(image, lang=settings.ocr_language)
            target.write_text(text, encoding="utf-8")
        words = len(re.findall(r"\b[\w'-]+\b", text))
        skipped = words < settings.min_page_words
        print(f"Page {page_num}/{len(images)}: {'skipped' if skipped else words} "
              f"{'' if skipped else 'words'}")
        results.append({"pdf_page": page_num, "text": text, "word_count": words,
                        "skipped": skipped, "text_path": str(target)})
    return results

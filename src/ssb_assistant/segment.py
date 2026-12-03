import json
import re
from pathlib import Path
from .llm import ask_json
from .config import settings

SYSTEM = """You are a careful newspaper page segmentation assistant.
Split the supplied OCR text into separate complete articles. Preserve wording and facts.
Do not invent missing text. Keep the printed newspaper page number distinct from PDF page number.
Return exactly one complete JSON object with this shape. Include every article
whose text appears on the page, but keep each body faithful and concise: do not
repeat page furniture, advertisements, or OCR fragments that are not article
text. Do not add commentary or markdown fences. Make sure the JSON is complete.
{"date":"YYYY-MM-DD","section":"unknown","printed_page":null,"pdf_page":1,
 "articles":[{"headline":"","byline":null,"dateline":null,"body":"",
 "continues_on_page":null}]}
If OCR is uncertain, retain the text and add an [OCR UNCERTAIN] marker; do not silently repair names or numbers.
"""

# Keep this aligned with the editorial sections requested for daily processing.
# Matching is against the opening OCR text because section labels are printed
# near the top of these newspaper pages (and OCR occasionally drops letters).
TARGET_SECTIONS = {
    "the ideas page": ("the ideas page", "ideas page"),
    "explained": ("explained",),
    "nation": ("nation",),
    "the world": ("the world", "world"),
    "economy": ("economy",),
    "the editorial page": ("the editorial page", "editorial page"),
}


def _target_section(text: str) -> str | None:
    # Restrict detection to the page masthead so article body mentions don't
    # accidentally cause unrelated pages to be segmented.
    header_lines = [
        re.sub(r"[^a-z]+", " ", line.casefold()).strip()
        for line in text[:700].splitlines()
    ]
    for section, labels in TARGET_SECTIONS.items():
        normalized_labels = [re.sub(r"[^a-z]+", " ", label).strip() for label in labels]
        if any(line == label or line.startswith(label + " ") for line in header_lines for label in normalized_labels):
            return section
    # OCR sometimes drops the final letters of the printed "Explained" label.
    if "explaine" in header_lines:
        return "explained"
    return None

def split_page(date: str, pdf_page: int, text: str, section_hint: str = "unknown") -> dict:
    prompt = (f"Date: {date}\nPDF page: {pdf_page}\nSection hint: {section_hint}\n"
              "OCR text follows:\n" + text[:28000])
    payload, usage = ask_json(SYSTEM, prompt)
    payload.setdefault("date", date)
    payload.setdefault("pdf_page", pdf_page)
    payload.setdefault("section", section_hint)
    payload["_usage"] = usage
    if not isinstance(payload.get("articles"), list):
        raise ValueError("Segmentation output must contain an articles list.")
    return payload

def split_date(date: str, section_hint: str = "unknown") -> Path:
    ocr_dir = settings.resolve(Path("ocr") / date)
    out_dir = settings.resolve(Path("outputs") / date)
    out_dir.mkdir(parents=True, exist_ok=True)
    page_files = sorted(ocr_dir.glob("page_*.txt"))
    if not page_files:
        raise FileNotFoundError(f"No OCR page text found in {ocr_dir}")
    selected = [(path, _target_section(path.read_text(encoding="utf-8"))) for path in page_files]
    selected = [(path, section) for path, section in selected if section]
    if not selected:
        raise ValueError(f"No pages matched the target sections in {ocr_dir}")
    print("Selected pages: " + ", ".join(f"{path.name} ({section})" for path, section in selected))
    for page_file, section in selected:
        pdf_page = int(page_file.stem.split("_")[-1])
        payload = split_page(date, pdf_page, page_file.read_text(encoding="utf-8"), section)
        target = out_dir / f"page_{pdf_page:03d}.json"
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{page_file.name}: {len(payload['articles'])} articles -> {target}")
    return out_dir

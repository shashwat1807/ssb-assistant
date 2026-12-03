import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

class Settings:
    db_path = Path(os.getenv("SSB_DB_PATH", "data/ssb.db"))
    rules_path = Path(os.getenv("SPELIT_RULES_PATH", "data/gold/spelit-d_rules.md"))
    gold_path = Path(os.getenv("GOLD_SET_PATH", "data/gold/gold_set.csv"))
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "")
    model = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
    agent_model = os.getenv("ANTHROPIC_AGENT_MODEL", "claude-sonnet-4-5-20250929")
    ocr_dpi = int(os.getenv("OCR_DPI", "150"))
    ocr_language = os.getenv("OCR_LANGUAGE", "eng")
    min_page_words = int(os.getenv("MIN_PAGE_WORDS", "80"))
    rss_feeds = [x.strip() for x in os.getenv("RSS_FEEDS", "").split(",") if x.strip()]
    input_cost = float(os.getenv("INPUT_COST_PER_MILLION", "0"))
    output_cost = float(os.getenv("OUTPUT_COST_PER_MILLION", "0"))
    max_agent_steps = int(os.getenv("MAX_AGENT_STEPS", "6"))
    verification_lookback_days = int(os.getenv("VERIFICATION_LOOKBACK_DAYS", "365"))
    verification_top_k = int(os.getenv("VERIFICATION_TOP_K", "5"))
    verification_chunk_words = int(os.getenv("VERIFICATION_CHUNK_WORDS", "200"))

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else ROOT / path

settings = Settings()

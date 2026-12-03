# SSB Current Affairs AI Assistant

A local-first, personal SSB preparation system built around your SPELIT-D rules. It ingests newspaper PDFs through OCR, optionally ingests official RSS feeds, classifies articles, generates grounded notes, tracks stories, verifies claims, and creates daily revision questions.

## Sources

- Indian Express: place a legally obtained daily PDF in `pdfs/`; the `ocr` command converts each page to text using Tesseract.
- Article segmentation: the `split` command asks Claude to turn OCR page text into structured article records. Check its output against the newspaper before ingestion.
- PIB and MoD: optional RSS feeds are configured in `.env`. The repository does not guess feed URLs.
- The SPELIT-D rules and a hand-labelled gold set live in `data/gold/`. Gold-set dates and tags are normalised during evaluation.

Keep newspaper PDFs, OCR output, article clippings and the SQLite database private. Do not commit or republish copyrighted newspaper content. Check your subscription and the publisher's terms.

## 1. Setup (Mac)

```bash
cd ssb-assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

Install native OCR dependencies:

```bash
brew install tesseract poppler
```

Add your Anthropic API key to `.env`. Never paste it into source code or commit `.env`.

## 2. Add a newspaper PDF

The SPELIT-D rules (`data/gold/spelit-d_rules.md`) and the gold set (`data/gold/gold_set.csv`) are included. Place newspaper PDFs in `pdfs/`; its contents are ignored by Git. The gold set references clipping images in `clippings/`, which are kept private and not included in this repository.

## 3. Initialize the database

```bash
python -m ssb_assistant.cli init-db
```

## 4. Process an Indian Express PDF

```bash
python -m ssb_assistant.cli ocr pdfs/your-newspaper.pdf --date 2026-11-01
python -m ssb_assistant.cli split --date 2026-11-01
python -m ssb_assistant.cli ingest-json --date 2026-11-01
python -m ssb_assistant.cli classify --date 2026-11-01
python -m ssb_assistant.cli notes --date 2026-11-01
```

The OCR step caches one text file per PDF page under `ocr/YYYY-MM-DD/`. Segmentation writes JSON under `outputs/YYYY-MM-DD/`. You should inspect the JSON before ingestion: OCR and LLM segmentation can merge, omit or misread stories.

For a repeatable one-command run after you have checked the segmentation output:

```bash
python -m ssb_assistant.cli run-day pdfs/your-newspaper.pdf --date 2026-11-01
```

`run-day` performs OCR, segmentation, database ingestion, classification and note generation. It does not silently claim that segmentation is perfect.

## 5. Optional PIB / MoD RSS ingestion

Add verified RSS URLs to `RSS_FEEDS` in `.env`, comma-separated, then run:

```bash
python -m ssb_assistant.cli ingest-rss
```

Feed titles are used to identify the source label. Verify feed URLs before use; government feed endpoints can change.

## 6. Dashboard

```bash
streamlit run app.py
```

Tabs: briefing, threads, questions, review queue and agent traces.

## 7. Evaluation

```bash
python -m ssb_assistant.cli eval-classifier
```

The gold set is a small hand-labelled set. Metrics are descriptive, not statistically conclusive. `UNSURE` is treated as a review outcome, not as a positive or negative label. The script reports binary precision/recall on rows labelled yes/no and separately reports unsure counts.

## 8. Agents

Run the thread agent on an article already ingested and classified:

```bash
python -m ssb_assistant.cli thread-agent --article-id 1
```

Generate questions:

```bash
python -m ssb_assistant.cli make-questions --date 2026-11-01
```

Verify notes:

```bash
python -m ssb_assistant.cli verify --date 2026-11-01
```

The Thread Agent and Adaptive Tester use a **custom tool loop**, not LangChain/CrewAI. The harness enforces an allow-list and maximum steps, records traces and routes failures to review. Verification now uses a claim-level RAG workflow: it extracts atomic claims from a note, retrieves paragraph chunks from the source article and locally stored PIB/MoD articles with dense and BM25 search, fuses rankings with Reciprocal Rank Fusion, and asks Claude for separate evidence verdicts. Verified quotes and source links are stored in SQLite. A missing retrieval match is treated as insufficient evidence, not as proof of falsity.

## 9. Tests

```bash
pytest
```

## 10. Known MVP limitations

- Article segmentation is LLM-assisted and requires human spot-checking.
- RSS URLs are deliberately not hardcoded.
- Official-source verification only works when a matching official article has been ingested; no unsupported external claim is made.
- RAG verification indexes only the original article and locally ingested PIB/MoD records. The official evidence window, chunk size and top-k are configurable with `VERIFICATION_LOOKBACK_DAYS`, `VERIFICATION_CHUNK_WORDS` and `VERIFICATION_TOP_K`.
- Dense retrieval uses `all-MiniLM-L6-v2` when available and a stable hashing-vector fallback otherwise; retrieval scans the local SQLite chunk set exactly and does not use FAISS or a hosted vector database.
- Embeddings use `sentence-transformers` if installed. A TF-IDF cosine-similarity fallback is used otherwise.
- Model pricing is account/model dependent. Set the price variables in `.env` to calculate estimated cost; token counts are still logged.
- This is a personal local application, not a public multi-user service.

## Architecture

```mermaid
flowchart TD
  A[Indian Express PDF] --> B[OCR: Tesseract]
  B --> C[LLM article segmentation]
  D[PIB / MoD RSS] --> E[RSS parser]
  C --> F[SQLite articles]
  E --> F
  F --> G[SPELIT-D classifier]
  G --> H[Grounded note writer]
  H --> I[Thread agent]
  H --> J[Verification agent]
  H --> K[Adaptive tester]
  I --> L[(SQLite state + traces)]
  J --> L
  K --> L
  F --> L
  L --> M[Streamlit dashboard]
```

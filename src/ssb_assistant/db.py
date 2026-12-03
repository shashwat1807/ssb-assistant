import sqlite3
from pathlib import Path
from .config import settings

SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS articles (
 id INTEGER PRIMARY KEY,
 article_date TEXT NOT NULL, source TEXT NOT NULL, section TEXT, printed_page INTEGER,
 pdf_page INTEGER, headline TEXT NOT NULL, byline TEXT, dateline TEXT, body TEXT NOT NULL,
 url TEXT, content_hash TEXT NOT NULL UNIQUE, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS classifications (
 id INTEGER PRIMARY KEY, article_id INTEGER NOT NULL UNIQUE REFERENCES articles(id),
 decision TEXT NOT NULL CHECK(decision IN ('yes','no','unsure')),
 tags TEXT, main_tag TEXT, reason TEXT, model TEXT, prompt_version TEXT,
 created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS notes (
 id INTEGER PRIMARY KEY, article_id INTEGER NOT NULL UNIQUE REFERENCES articles(id),
 event TEXT, what_happened TEXT, background TEXT, explainer TEXT, views TEXT,
 source_line TEXT, your_take TEXT DEFAULT '', verification_status TEXT DEFAULT 'unchecked',
 created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS threads (
 id INTEGER PRIMARY KEY, title TEXT NOT NULL, main_tag TEXT, summary TEXT DEFAULT '',
 summary_updated_at TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
 updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS thread_updates (
 id INTEGER PRIMARY KEY, thread_id INTEGER NOT NULL REFERENCES threads(id),
 article_id INTEGER NOT NULL REFERENCES articles(id), update_text TEXT NOT NULL,
 decided_by TEXT NOT NULL, confidence REAL, added_at TEXT DEFAULT CURRENT_TIMESTAMP,
 UNIQUE(thread_id, article_id)
);
CREATE TABLE IF NOT EXISTS review_queue (
 id INTEGER PRIMARY KEY, item_type TEXT NOT NULL, item_id INTEGER NOT NULL,
 reason TEXT NOT NULL, status TEXT DEFAULT 'pending', created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS agent_traces (
 id INTEGER PRIMARY KEY, agent_name TEXT NOT NULL, item_id INTEGER, status TEXT NOT NULL,
 trace_json TEXT NOT NULL, input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0,
 estimated_cost_usd REAL DEFAULT 0, started_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS questions (
 id INTEGER PRIMARY KEY, question_date TEXT NOT NULL, topic TEXT NOT NULL,
 question TEXT NOT NULL, model_answer TEXT NOT NULL, rubric TEXT NOT NULL,
 source_article_ids TEXT, due_date TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS review_scores (
 id INTEGER PRIMARY KEY, question_id INTEGER NOT NULL REFERENCES questions(id),
 score INTEGER NOT NULL, reviewed_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS evidence_documents (
 id INTEGER PRIMARY KEY, article_id INTEGER NOT NULL UNIQUE REFERENCES articles(id),
 source TEXT NOT NULL, title TEXT NOT NULL, article_date TEXT, document_hash TEXT NOT NULL,
 embedding_model TEXT, ingestion_status TEXT NOT NULL DEFAULT 'pending', exclusion_reason TEXT,
 indexed_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS evidence_chunks (
 id INTEGER PRIMARY KEY, article_id INTEGER NOT NULL REFERENCES articles(id),
 chunk_index INTEGER NOT NULL, chunk_text TEXT NOT NULL, paragraph_start INTEGER,
 paragraph_end INTEGER, document_hash TEXT NOT NULL, embedding BLOB NOT NULL,
 embedding_model TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
 UNIQUE(article_id, document_hash, chunk_index)
);
CREATE TABLE IF NOT EXISTS note_claims (
 id INTEGER PRIMARY KEY, note_id INTEGER NOT NULL REFERENCES notes(id),
 article_id INTEGER NOT NULL REFERENCES articles(id), ordinal INTEGER NOT NULL,
 claim_text TEXT NOT NULL, note_section TEXT, entities_json TEXT NOT NULL DEFAULT '[]',
 claim_date TEXT, claim_type TEXT, article_verdict TEXT NOT NULL DEFAULT 'insufficient_evidence'
   CHECK(article_verdict IN ('supported','contradicted','insufficient_evidence')),
 official_verdict TEXT NOT NULL DEFAULT 'insufficient_evidence'
   CHECK(official_verdict IN ('supported','contradicted','insufficient_evidence')),
 verdict TEXT NOT NULL DEFAULT 'insufficient_evidence'
   CHECK(verdict IN ('supported','contradicted','insufficient_evidence')),
 rationale TEXT, verifier_model TEXT, verified_at TEXT DEFAULT CURRENT_TIMESTAMP,
 UNIQUE(note_id, ordinal)
);
CREATE TABLE IF NOT EXISTS claim_evidence (
 id INTEGER PRIMARY KEY, claim_id INTEGER NOT NULL REFERENCES note_claims(id) ON DELETE CASCADE,
 evidence_chunk_id INTEGER NOT NULL REFERENCES evidence_chunks(id) ON DELETE CASCADE,
 collection TEXT NOT NULL CHECK(collection IN ('source_article','official')),
 dense_rank INTEGER, lexical_rank INTEGER, fused_rank INTEGER NOT NULL,
 fused_score REAL NOT NULL, evidence_quote TEXT,
 UNIQUE(claim_id, evidence_chunk_id)
);
CREATE INDEX IF NOT EXISTS idx_articles_date ON articles(article_date);
CREATE INDEX IF NOT EXISTS idx_updates_thread ON thread_updates(thread_id, added_at);
CREATE INDEX IF NOT EXISTS idx_review_status ON review_queue(status);
CREATE INDEX IF NOT EXISTS idx_evidence_source_date ON articles(source, article_date);
CREATE INDEX IF NOT EXISTS idx_evidence_chunk_article ON evidence_chunks(article_id, chunk_index);
CREATE INDEX IF NOT EXISTS idx_claim_article_verdict ON note_claims(article_id, verdict);
CREATE INDEX IF NOT EXISTS idx_claim_evidence_claim_rank ON claim_evidence(claim_id, fused_rank);
"""

def connect():
    db_path = settings.resolve(settings.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con

def init_db():
    with connect() as con:
        con.executescript(SCHEMA)

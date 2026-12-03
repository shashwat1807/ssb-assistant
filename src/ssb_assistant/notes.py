from .db import connect
from .llm import ask_json

SYSTEM = """Write a concise, accurate SSB current-affairs note using ONLY the supplied article.
Never add facts from memory. If background is absent, say 'Not covered in the article.'
Preserve exact names, dates, quantities and attribution. Do not infer causality.
For E, L and T add a short jargon/basic-principle explainer if useful; otherwise return empty.
For P, describe views with attribution as presented in the article; do not manufacture balance.
Return JSON: {"event":"","what_happened":"","background":"","explainer":"",
"views":"","source_line":"","your_take":""}. your_take must be an empty string for the user.
"""

def write_note(article_id: int) -> dict:
    with connect() as con:
        row = con.execute("""
          SELECT a.*, c.tags, c.decision FROM articles a
          JOIN classifications c ON c.article_id=a.id WHERE a.id=?
        """, (article_id,)).fetchone()
        if not row:
            raise ValueError(f"Article {article_id} is missing or not classified.")
        if row["decision"] != "yes":
            raise ValueError("Notes are generated only for articles classified yes.")
        user = (f"Article date: {row['article_date']}\nSource: {row['source']}\n"
                f"Section: {row['section']}\nPrinted page: {row['printed_page']}\n"
                f"Tags: {row['tags']}\nHeadline: {row['headline']}\n"
                f"Article body:\n{row['body'][:14000]}")
        note, _usage = ask_json(SYSTEM, user)
        source_line = (f"{row['source']}, {row['article_date']}, "
                       f"{row['section'] or 'section unknown'}, p.{row['printed_page'] or '—'}")
        note["source_line"] = source_line
        con.execute("""
          INSERT OR REPLACE INTO notes
          (article_id,event,what_happened,background,explainer,views,source_line,your_take)
          VALUES (?,?,?,?,?,?,?, '')
        """, (article_id, note.get("event",""), note.get("what_happened",""),
              note.get("background","Not covered in the article."),
              note.get("explainer",""), note.get("views",""), source_line))
        return note

def write_notes_for_date(date: str) -> int:
    with connect() as con:
        ids = [r["id"] for r in con.execute("""
          SELECT a.id FROM articles a JOIN classifications c ON c.article_id=a.id
          WHERE a.article_date=? AND c.decision='yes'
        """, (date,)).fetchall()]
    for article_id in ids:
        write_note(article_id)
    return len(ids)

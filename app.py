from pathlib import Path
import streamlit as st
from ssb_assistant.db import connect, init_db
from ssb_assistant.config import settings

st.set_page_config(page_title="SSB Current Affairs", layout="wide")
init_db()
con = connect()

st.title("SSB Current Affairs Assistant")
st.caption("Local SPELIT-D briefing · Story continuity · Revision")

tabs = st.tabs(["Briefing", "Threads", "Questions", "Review queue", "Agent traces"])

with tabs[0]:
    date = st.date_input("Briefing date")
    rows = con.execute("""
        SELECT a.id, a.headline, a.source, a.section, a.printed_page,
               c.decision, c.tags, n.event, n.what_happened, n.background,
               n.explainer, n.views, n.source_line, n.your_take
        FROM articles a
        LEFT JOIN classifications c ON c.article_id=a.id
        LEFT JOIN notes n ON n.article_id=a.id
        WHERE a.article_date=? AND c.decision='yes'
        ORDER BY a.source, a.printed_page, a.id
    """, (date.isoformat(),)).fetchall()
    if not rows:
        st.info("No classified notes for this date yet.")
    for r in rows:
        with st.expander(f"{r['tags'] or 'Untagged'} · {r['headline']}"):
            st.write(f"**Source:** {r['source']} · {r['section'] or ''} · p.{r['printed_page'] or '—'}")
            st.write("**What happened**")
            st.write(r["what_happened"] or "Note not generated.")
            st.write("**Background**")
            st.write(r["background"] or "Not covered in the article.")
            if r["explainer"]:
                st.write("**Explainer**")
                st.write(r["explainer"])
            if r["views"]:
                st.write("**Views as presented in the source**")
                st.write(r["views"])
            st.write(f"**Source:** {r['source_line'] or r['source']}")
            st.text_area("Your two-line take (write this yourself)", value=r["your_take"] or "",
                         key=f"take-{r['id']}")

with tabs[1]:
    threads = con.execute("SELECT * FROM threads ORDER BY updated_at DESC").fetchall()
    if not threads:
        st.info("No story threads yet. Run the thread agent after ingesting articles.")
    for t in threads:
        with st.expander(f"{t['title']} · {t['main_tag'] or '—'}"):
            st.write(t["summary"] or "")
            updates = con.execute("""
                SELECT tu.added_at, tu.update_text, tu.decided_by, tu.confidence
                FROM thread_updates tu WHERE tu.thread_id=? ORDER BY tu.added_at
            """, (t["id"],)).fetchall()
            for u in updates:
                st.markdown(f"- **{u['added_at']}** — {u['update_text']} "
                            f"_(by {u['decided_by']}, confidence {u['confidence']})_")

with tabs[2]:
    date = st.date_input("Question date", key="qdate")
    qs = con.execute("SELECT * FROM questions WHERE question_date=? ORDER BY id",
                     (date.isoformat(),)).fetchall()
    if not qs:
        st.info("No questions generated for this date.")
    for q in qs:
        with st.expander(q["question"]):
            st.write(f"**Topic:** {q['topic']}")
            if st.button("Reveal answer and rubric", key=f"reveal-{q['id']}"):
                st.write(q["model_answer"])
                st.write("**Rubric**")
                st.write(q["rubric"])
            score = st.slider("Self-assessment (0–5)", 0, 5, 0, key=f"score-{q['id']}")
            if st.button("Save self-assessment", key=f"save-{q['id']}"):
                con.execute("INSERT INTO review_scores(question_id, score, reviewed_at) "
                            "VALUES (?, ?, datetime('now'))", (q["id"], score))
                con.commit()
                st.success("Saved.")

with tabs[3]:
    items = con.execute("""
        SELECT rq.id, rq.item_type, rq.item_id, rq.reason, rq.status, a.headline
        FROM review_queue rq LEFT JOIN articles a
          ON rq.item_type='article' AND rq.item_id=a.id
        WHERE rq.status='pending' ORDER BY rq.created_at
    """).fetchall()
    if not items:
        st.info("Review queue is empty.")
    for item in items:
        st.write(f"**{item['item_type']} #{item['item_id']}** — "
                 f"{item['headline'] or ''} — {item['reason']}")
        if st.button("Mark reviewed", key=f"review-{item['id']}"):
            con.execute("UPDATE review_queue SET status='reviewed' WHERE id=?", (item["id"],))
            con.commit()
            st.rerun()

with tabs[4]:
    traces = con.execute("SELECT * FROM agent_traces ORDER BY started_at DESC LIMIT 100").fetchall()
    for trace in traces:
        with st.expander(f"{trace['agent_name']} · {trace['status']} · {trace['started_at']}"):
            st.code(trace["trace_json"], language="json")
            st.write(f"Tokens: {trace['input_tokens']} in / {trace['output_tokens']} out · "
                     f"Estimated cost: ${trace['estimated_cost_usd'] or 0:.6f}")

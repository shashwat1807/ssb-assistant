import json
from .db import connect
from .harness import Tool, run_agent
from .llm import ask_json
from .config import settings
from .rag_verification import (
    extract_claims, prepare_evidence, retrieve_for_claim, verify_claim,
)

def _article(article_id):
    with connect() as con:
        r = con.execute("SELECT * FROM articles WHERE id=?", (article_id,)).fetchone()
        return dict(r) if r else None

def thread_agent(article_id: int):
    article = _article(article_id)
    if not article: raise ValueError("Article not found.")
    with connect() as con:
        candidates = con.execute("SELECT * FROM threads ORDER BY updated_at DESC LIMIT 100").fetchall()
    # shortlist with local similarity; small corpus makes this fast and transparent
    from .embeddings import embed, cosine_scores
    thread_list = [dict(t) for t in candidates]
    if thread_list:
        texts = [f"{t['title']} {t['summary']} {t['main_tag'] or ''}" for t in thread_list]
        vecs = embed(texts + [article["headline"] + " " + article["body"][:1500]])
        scores = cosine_scores(vecs[-1], vecs[:-1])
        ranked = sorted(zip(thread_list, scores), key=lambda x: x[1], reverse=True)[:5]
        shortlist = [{"id":t["id"],"title":t["title"],"summary":t["summary"],
                      "main_tag":t["main_tag"],"similarity":round(float(s),3)}
                     for t,s in ranked]
    else:
        shortlist = []

    def search_threads(_):
        return {"candidates":shortlist}
    def get_thread(args):
        with connect() as con:
            r=con.execute("SELECT * FROM threads WHERE id=?",(args["thread_id"],)).fetchone()
            return dict(r) if r else {"error":"not found"}
    def attach_article(args):
        with connect() as con:
            thread=con.execute("SELECT * FROM threads WHERE id=?",(args["thread_id"],)).fetchone()
            if not thread: return {"error":"thread not found"}
            con.execute("""INSERT OR IGNORE INTO thread_updates
              (thread_id,article_id,update_text,decided_by,confidence)
              VALUES (?,?,?,?,?)""",(args["thread_id"],article_id,args["update_text"],
                                      "agent",args["confidence"]))
            updates=con.execute("SELECT update_text FROM thread_updates WHERE thread_id=? ORDER BY added_at",
                                (args["thread_id"],)).fetchall()
            summary="\n".join("- "+u["update_text"] for u in updates)
            con.execute("UPDATE threads SET summary=?,summary_updated_at=datetime('now'),"
                        "updated_at=datetime('now') WHERE id=?",(summary,args["thread_id"]))
        return {"attached":True,"thread_id":args["thread_id"]}
    def create_thread(args):
        with connect() as con:
            cur=con.execute("INSERT INTO threads(title,main_tag) VALUES (?,?)",
                            (args["title"],args.get("main_tag")))
            tid=cur.lastrowid
            con.execute("""INSERT INTO thread_updates
              (thread_id,article_id,update_text,decided_by,confidence)
              VALUES (?,?,?,?,?)""",(tid,article_id,args["update_text"],"agent",
                                      args["confidence"]))
            con.execute("UPDATE threads SET summary=? WHERE id=?",(args["update_text"],tid))
        return {"created":True,"thread_id":tid}
    def flag_for_review(args):
        with connect() as con:
            con.execute("INSERT INTO review_queue(item_type,item_id,reason) VALUES ('article',?,?)",
                        (article_id,args["reason"]))
        return {"queued":True}
    tools=[
      Tool("search_threads","Return the five candidate story threads.",{"type":"object","properties":{},"required":[]},search_threads),
      Tool("get_thread","Read one thread.",{"type":"object","properties":{"thread_id":{"type":"integer"}},"required":["thread_id"]},get_thread),
      Tool("attach_article","Attach article to existing thread.",{"type":"object","properties":{"thread_id":{"type":"integer"},"update_text":{"type":"string"},"confidence":{"type":"number"}},"required":["thread_id","update_text","confidence"]},attach_article),
      Tool("create_thread","Start a new story thread.",{"type":"object","properties":{"title":{"type":"string"},"main_tag":{"type":["string","null"]},"update_text":{"type":"string"},"confidence":{"type":"number"}},"required":["title","update_text","confidence"]},create_thread),
      Tool("flag_for_review","Send uncertain match to human review.",{"type":"object","properties":{"reason":{"type":"string"}},"required":["reason"]},flag_for_review),
    ]
    system="""You are the thread-resolution agent. Decide whether this article continues one of the
candidate story threads or starts a genuinely new story. Use tools; do not invent history.
If no candidate is a strong match or confidence is below 0.70, flag for review.
Use attach_article or create_thread only when justified. Finish with a short explanation."""
    user=f"Article: {article['headline']}\nDate: {article['article_date']}\nBody:\n{article['body'][:3500]}"
    return run_agent("thread_agent",article_id,system,user,tools)

def verification_agent(article_id: int):
    article=_article(article_id)
    with connect() as con:
        note_row=con.execute("SELECT * FROM notes WHERE article_id=?",(article_id,)).fetchone()
        note=dict(note_row) if note_row else None
    if not article or not note: raise ValueError("Article/note missing.")
    trace=[]
    input_tokens=output_tokens=0
    try:
        claims, usage=extract_claims(note)
        input_tokens += usage.get("input_tokens",0)
        output_tokens += usage.get("output_tokens",0)
        trace.append({"step":"extract_claims","claim_count":len(claims),
                      "model":usage.get("model")})

        prepared=prepare_evidence(article,claims)
        trace.append({"step":"prepare_evidence","embedding_model":prepared["model"],
                      "indexed_documents":prepared["indexed_documents"],
                      "official_documents_in_window":prepared["official_documents_in_window"],
                      "source_chunks":len(prepared["source_chunks"]),
                      "official_chunks":len(prepared["official_chunks"])})

        verified=[]
        for ordinal,claim in enumerate(claims,1):
            retrieved=retrieve_for_claim(claim,article["headline"],prepared)
            verdict,usage=verify_claim(claim,retrieved)
            input_tokens += usage.get("input_tokens",0)
            output_tokens += usage.get("output_tokens",0)
            verified.append({"ordinal":ordinal,"claim":claim,"verdict":verdict,
                             "retrieved":retrieved,"model":usage.get("model")})
            trace.append({"step":"verify_claim","ordinal":ordinal,
                          "claim":claim["claim_text"],"verdict":verdict["verdict"],
                          "article_verdict":verdict["article_verdict"],
                          "official_verdict":verdict["official_verdict"],
                          "article_evidence":[x["chunk_id"] for x in verdict["article_evidence"]],
                          "official_evidence":[x["chunk_id"] for x in verdict["official_evidence"]]})

        # An empty extraction is not proof that the note contains no factual
        # claims; send it for human review instead of silently passing it.
        needs_review=(not verified or any(
            item["verdict"]["verdict"] != "supported" for item in verified
        ))
        with connect() as con:
            # Replace the prior claim-level result as one transaction, keeping
            # old evidence chunks reusable across future verification runs.
            old_claims=con.execute("SELECT id FROM note_claims WHERE note_id=?",
                                   (note["id"],)).fetchall()
            old_ids=[row["id"] for row in old_claims]
            if old_ids:
                marks=",".join("?" for _ in old_ids)
                con.execute(f"DELETE FROM review_queue WHERE item_type='note_claim' "
                             f"AND status='pending' AND item_id IN ({marks})",old_ids)
            con.execute("DELETE FROM note_claims WHERE note_id=?",(note["id"],))
            for item in verified:
                claim=item["claim"]
                result=item["verdict"]
                cur=con.execute("""INSERT INTO note_claims
                    (note_id,article_id,ordinal,claim_text,note_section,entities_json,
                     claim_date,claim_type,article_verdict,official_verdict,verdict,
                     rationale,verifier_model)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", (note["id"],article_id,item["ordinal"],claim["claim_text"],
                     claim["note_section"],json.dumps(claim["entities"],ensure_ascii=False),
                     claim["claim_date"],claim["claim_type"],result["article_verdict"],
                     result["official_verdict"],result["verdict"],result["rationale"],item["model"]))
                claim_id=cur.lastrowid
                for collection,key in (("source_article","article_evidence"),
                                       ("official","official_evidence")):
                    citations={entry["chunk_id"]:entry["quote"] for entry in result[key]}
                    for rank,retrieved_row in enumerate(item["retrieved"][collection],1):
                        con.execute("""INSERT INTO claim_evidence
                            (claim_id,evidence_chunk_id,collection,dense_rank,lexical_rank,
                             fused_rank,fused_score,evidence_quote)
                            VALUES (?,?,?,?,?,?,?,?)""", (claim_id,retrieved_row["chunk_id"],collection,
                             retrieved_row["dense_rank"],retrieved_row["lexical_rank"],
                             rank,retrieved_row["fused_score"],
                             citations.get(retrieved_row["chunk_id"])))
                if result["verdict"] != "supported":
                    reason=(f"{result['verdict']}: {claim['claim_text']} — "
                            f"{result['rationale'] or 'Evidence was insufficient or conflicting.'}")
                    pending=con.execute("""SELECT 1 FROM review_queue
                        WHERE item_type='note_claim' AND item_id=? AND status='pending' LIMIT 1""", (claim_id,)).fetchone()
                    if not pending:
                        con.execute("INSERT INTO review_queue(item_type,item_id,reason) VALUES (?,?,?)",
                                    ("note_claim",claim_id,reason[:4000]))
            if not verified:
                con.execute("INSERT INTO review_queue(item_type,item_id,reason) VALUES (?,?,?)",
                            ("verification",article_id,
                             "No factual claims were extracted from the note; review extraction and note content."))
            con.execute("UPDATE notes SET verification_status=? WHERE id=?",
                        ("needs_review" if needs_review else "reviewed",note["id"]))

        cost=(input_tokens*settings.input_cost+output_tokens*settings.output_cost)/1_000_000
        with connect() as con:
            con.execute("""INSERT INTO agent_traces
                (agent_name,item_id,status,trace_json,input_tokens,output_tokens,estimated_cost_usd)
                VALUES (?,?,?,?,?,?,?)""", ("verification_agent",article_id,"completed",
                 json.dumps(trace,ensure_ascii=False,indent=2),input_tokens,output_tokens,cost))
        return {"status":"completed","claims_checked":len(verified),
                "needs_review":needs_review,"claims":[
                    {"claim":x["claim"]["claim_text"],**x["verdict"]} for x in verified],
                "trace":trace,"input_tokens":input_tokens,"output_tokens":output_tokens,
                "estimated_cost_usd":cost}
    except Exception as exc:
        trace.append({"error":str(exc)})
        with connect() as con:
            con.execute("UPDATE notes SET verification_status='needs_review' WHERE id=?",
                        (note["id"],))
            con.execute("INSERT INTO review_queue(item_type,item_id,reason) VALUES (?,?,?)",
                        ("verification",article_id,f"RAG verification failed: {exc}"[:4000]))
            cost=(input_tokens*settings.input_cost+output_tokens*settings.output_cost)/1_000_000
            con.execute("""INSERT INTO agent_traces
                (agent_name,item_id,status,trace_json,input_tokens,output_tokens,estimated_cost_usd)
                VALUES (?,?,?,?,?,?,?)""", ("verification_agent",article_id,"failed",
                 json.dumps(trace,ensure_ascii=False,indent=2),input_tokens,output_tokens,cost))
        return {"status":"failed","result":f"Verification failed safely: {exc}",
                "trace":trace,"input_tokens":input_tokens,"output_tokens":output_tokens,
                "estimated_cost_usd":cost}

def adaptive_tester(date: str):
    with connect() as con:
        article_rows=con.execute("""
          SELECT a.id,a.headline,a.article_date,n.what_happened,n.background,n.explainer,n.views
          FROM articles a JOIN notes n ON n.article_id=a.id
          WHERE a.article_date=? ORDER BY a.id
        """,(date,)).fetchall()
    if not article_rows:
        return {"status":"no_notes","message":"No notes exist for this date."}
    article_context=[dict(r) for r in article_rows]

    def get_weak_topics(_):
        with connect() as con:
            rows=con.execute("""
              SELECT q.topic, AVG(rs.score) avg_score, COUNT(*) attempts
              FROM questions q JOIN review_scores rs ON rs.question_id=q.id
              GROUP BY q.topic ORDER BY avg_score ASC LIMIT 10
            """).fetchall()
        return {"weak_topics":[dict(r) for r in rows]}

    def get_thread(args):
        with connect() as con:
            row=con.execute("SELECT * FROM threads WHERE id=?",(args["thread_id"],)).fetchone()
            updates=con.execute("""SELECT added_at,update_text FROM thread_updates
              WHERE thread_id=? ORDER BY added_at""",(args["thread_id"],)).fetchall()
        return {"thread":dict(row) if row else None,"timeline":[dict(x) for x in updates]}

    def generate_question(args):
        with connect() as con:
            cur=con.execute("""INSERT INTO questions
              (question_date,topic,question,model_answer,rubric,source_article_ids,due_date)
              VALUES (?,?,?,?,?,?,?)""",
              (date,args["topic"],args["question"],args["model_answer"],args["rubric"],
               json.dumps(args.get("source_article_ids",[])),args.get("due_date",date)))
        return {"created":True,"question_id":cur.lastrowid}

    def grade_answer(args):
        payload,_=ask_json("""Assess a typed SSB answer against the supplied source-derived rubric.
Do not reward unsupported facts. Return JSON {"score":0,"covered_points":[],"missing_points":[],
"unsupported_claims":[],"feedback":""}. Score is 0-5.""",
          f"QUESTION: {args['question']}\nRUBRIC: {args['rubric']}\nANSWER: {args['answer']}")
        return payload

    tools=[
      Tool("get_weak_topics","Return topics with the lowest self-assessment scores.",
           {"type":"object","properties":{},"required":[]},get_weak_topics),
      Tool("get_thread","Retrieve a story thread and its dated timeline.",
           {"type":"object","properties":{"thread_id":{"type":"integer"}},"required":["thread_id"]},get_thread),
      Tool("generate_question","Create one question with model answer and marking rubric.",
           {"type":"object","properties":{"topic":{"type":"string"},"question":{"type":"string"},
             "model_answer":{"type":"string"},"rubric":{"type":"string"},
             "source_article_ids":{"type":"array","items":{"type":"integer"}},
             "due_date":{"type":"string"}},
            "required":["topic","question","model_answer","rubric"]},generate_question),
      Tool("grade_answer","Optionally grade a typed answer against its rubric.",
           {"type":"object","properties":{"question":{"type":"string"},"rubric":{"type":"string"},
             "answer":{"type":"string"}},
            "required":["question","rubric","answer"]},grade_answer),
    ]
    system="""You are an adaptive SSB revision agent. Use get_weak_topics to identify weak areas.
Use the supplied notes as the only source of facts. Generate 3 to 5 subjective questions, each with
a model answer and 3-5 point rubric, using generate_question. Prefer weak older topics when relevant.
Use spaced repetition due dates around 1, 7 and 30 days for older threads; today's questions are due
today. Do not grade answers unless an answer is explicitly supplied. Never invent a source fact."""
    user=f"Today's date: {date}\nToday's source-grounded notes:\n{json.dumps(article_context,ensure_ascii=False)[:16000]}"
    return run_agent("adaptive_tester_agent",0,system,user,tools)

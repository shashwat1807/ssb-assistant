import json
from pathlib import Path
from .config import settings
from .db import connect
from .llm import ask_json

SYSTEM = """You are an SSB current-affairs relevance classifier.
Apply the supplied SPELIT-D rules exactly. Judge article body, not headline alone.
Return JSON: {"decision":"yes|no|unsure","tags":["E","I"],"main_tag":"E",
"reason":"one concise sentence"}.
Use only tags S,P,E,L,I,T,D. Put the most important tag first. For no, tags=[] and main_tag=null.
If evidence is insufficient or rules genuinely leave ambiguity, choose unsure.
Do not treat a mere keyword mention as sufficient relevance.
"""

def classify_text(headline: str, body: str, rules: str) -> tuple[dict,dict]:
    payload, usage = ask_json(SYSTEM, f"SPELIT-D RULES:\n{rules}\n\nARTICLE:\n"
                                      f"HEADLINE: {headline}\nBODY:\n{body[:12000]}")
    decision = str(payload.get("decision","unsure")).lower()
    if decision not in {"yes","no","unsure"}:
        decision = "unsure"
    allowed = {"S","P","E","L","I","T","D"}
    tags = [x for x in payload.get("tags",[]) if x in allowed]
    if decision == "no":
        tags = []
    payload.update({"decision":decision,"tags":tags,
                    "main_tag": tags[0] if tags else None})
    return payload, usage

def classify_pending(date: str | None = None) -> int:
    rules = settings.resolve(settings.rules_path).read_text(encoding="utf-8")
    with connect() as con:
        sql = "SELECT a.* FROM articles a LEFT JOIN classifications c ON c.article_id=a.id WHERE c.id IS NULL"
        args = []
        if date:
            sql += " AND a.article_date=?"
            args.append(date)
        rows = con.execute(sql, args).fetchall()
        count = 0
        for row in rows:
            result, usage = classify_text(row["headline"], row["body"], rules)
            con.execute("""
              INSERT OR REPLACE INTO classifications
              (article_id,decision,tags,main_tag,reason,model,prompt_version)
              VALUES (?,?,?,?,?,?,?)
            """, (row["id"], result["decision"], ";".join(result["tags"]),
                  result["main_tag"], result.get("reason",""), usage.get("model"),
                  "spelit-d-v1"))
            if result["decision"] == "unsure":
                con.execute("INSERT INTO review_queue(item_type,item_id,reason) VALUES ('article',?,?)",
                            (row["id"], result.get("reason","Classifier unsure")))
            count += 1
        return count

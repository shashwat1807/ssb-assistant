import re
import pandas as pd
from .config import settings
from .classify import classify_text
from .db import connect

def normalize_label(value):
    value=str(value).strip().lower()
    return {"yes":"yes","no":"no","unsure":"unsure"}.get(value,"unsure")

def normalize_date(value):
    value=str(value).strip()
    if not value or value.lower()=="nan":
        return ""
    # The supplied sheet mixes YYYY/MM/DD and M/D/YYYY.
    if re.match(r"^\d{4}[/-]\d{1,2}[/-]\d{1,2}$", value):
        return pd.to_datetime(value, yearfirst=True).date().isoformat()
    return pd.to_datetime(value, dayfirst=False).date().isoformat()

def evaluate_classifier() -> dict:
    df=pd.read_csv(settings.resolve(settings.gold_path), keep_default_na=False)
    rules=settings.resolve(settings.rules_path).read_text(encoding="utf-8")
    predictions=[]
    unmatched=[]
    with connect() as con:
        articles=con.execute("SELECT * FROM articles").fetchall()
        for _,row in df.iterrows():
            gold_date=normalize_date(row.get("date",""))
            headline=" ".join(str(row["headline"]).split()).casefold()
            page=str(row.get("page","")).strip()
            match=None
            for article in articles:
                db_headline=" ".join(article["headline"].split()).casefold()
                if article["article_date"]==gold_date and db_headline==headline:
                    if not page or str(article["printed_page"] or "")==page:
                        match=article
                        break
            if match:
                body=match["body"]
            else:
                # Explicit fallback: the supplied gold sheet has reasons but not article bodies.
                # This is a diagnostic proxy, not a valid full-text classifier evaluation.
                body=str(row.get("your_reason",""))
                unmatched.append(int(row["id"]))
            result,_=classify_text(str(row["headline"]),body,rules)
            predictions.append(result["decision"])
    df["gold"]=df["would_note"].map(normalize_label)
    df["predicted"]=predictions
    binary=df[df.gold.isin(["yes","no"])]
    tp=((binary.gold=="yes")&(binary.predicted=="yes")).sum()
    fp=((binary.gold=="no")&(binary.predicted=="yes")).sum()
    fn=((binary.gold=="yes")&(binary.predicted!="yes")).sum()
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    return {"rows":len(df),"gold_yes":int((df.gold=="yes").sum()),
            "gold_no":int((df.gold=="no").sum()),"gold_unsure":int((df.gold=="unsure").sum()),
            "precision":precision,"recall":recall,
            "model_unsure":int((df.predicted=="unsure").sum()),
            "unmatched_gold_ids":unmatched,
            "evaluation_warning":("Some rows used your_reason instead of full article body. "
              "Link gold rows to ingested articles before reporting final metrics." if unmatched else None),
            "disagreements":df[df.gold!=df.predicted][["id","headline","gold","predicted"]].to_dict("records")}

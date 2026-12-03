import hashlib, json
from pathlib import Path
from .db import connect
from .config import settings

def content_hash(date, page, headline, source):
    raw = "|".join([str(date), str(page or ""), headline.strip().lower(), source])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def insert_article(article: dict, source="Indian Express") -> bool:
    date = article["date"]
    headline = article["headline"].strip()
    digest = content_hash(date, article.get("printed_page"), headline, source)
    with connect() as con:
        cur = con.execute("""
          INSERT OR IGNORE INTO articles
          (article_date,source,section,printed_page,pdf_page,headline,byline,dateline,body,url,content_hash)
          VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, (date, source, article.get("section"), article.get("printed_page"),
              article.get("pdf_page"), headline, article.get("byline"), article.get("dateline"),
              article.get("body",""), article.get("url"), digest))
        return cur.rowcount == 1

def ingest_json(date: str) -> tuple[int,int]:
    folder = settings.resolve(Path("outputs") / date)
    saved = skipped = 0
    for path in sorted(folder.glob("page_*.json")):
        payload = json.loads(path.read_text())
        for article in payload.get("articles", []):
            article.update({"date": date, "section": payload.get("section"),
                            "printed_page": payload.get("printed_page"),
                            "pdf_page": payload.get("pdf_page")})
            if not article.get("headline") or not article.get("body"):
                skipped += 1
                continue
            if insert_article(article):
                saved += 1
            else:
                skipped += 1
    return saved, skipped

def ingest_rss() -> dict:
    import feedparser
    counts = {}
    for feed_url in settings.rss_feeds:
        feed = feedparser.parse(feed_url)
        label = "PIB" if "pib" in feed_url.lower() or "press" in feed.feed.get("title","").lower() else "MoD"
        saved = skipped = 0
        for entry in feed.entries:
            published = entry.get("published_parsed")
            if not published:
                continue
            import datetime
            date = datetime.date(*published[:3]).isoformat()
            article = {"date": date, "headline": entry.get("title","").strip(),
                       "body": entry.get("summary",""), "url": entry.get("link"),
                       "section": label, "printed_page": None, "pdf_page": None}
            if not article["headline"] or not article["body"]:
                skipped += 1
            elif insert_article(article, source=label):
                saved += 1
            else:
                skipped += 1
        counts[label] = counts.get(label, {"saved":0,"skipped":0})
        counts[label]["saved"] += saved
        counts[label]["skipped"] += skipped
    return counts

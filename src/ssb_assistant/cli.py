import argparse, json
import re
from datetime import date, datetime
from pathlib import Path
from .db import init_db
from .ocr import ocr_pdf
from .segment import split_date
from .ingest import ingest_json, ingest_rss
from .classify import classify_pending
from .notes import write_notes_for_date
from .agents import thread_agent, verification_agent, adaptive_tester
from .evaluate import evaluate_classifier
from .config import settings


def _resolve_run_day_input(pdf_arg: str | None, date_arg: str | None) -> tuple[Path, str]:
    if pdf_arg:
        pdf = Path(pdf_arg)
    else:
        pdf_dir = settings.resolve(Path("pdfs"))
        candidates = sorted(
            (path for path in pdf_dir.glob("*.pdf") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(f"No PDF files found in {pdf_dir}")
        pdf = candidates[0]
        if len(candidates) > 1:
            print(f"Using newest PDF: {pdf} (found {len(candidates)} PDFs)")

    if not pdf.exists():
        raise FileNotFoundError(pdf)
    if date_arg:
        run_date = date_arg
    else:
        match = re.search(r"(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)", pdf.stem)
        if match:
            run_date = date(int(match.group(1)), int(match.group(2)), int(match.group(3))).isoformat()
        else:
            run_date = datetime.fromtimestamp(pdf.stat().st_mtime).date().isoformat()
            print(f"No YYYYMMDD date found in filename; using file date {run_date}")
    return pdf, run_date


def main():
    p=argparse.ArgumentParser(prog="ssb-assistant")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("init-db")
    o=sub.add_parser("ocr"); o.add_argument("pdf"); o.add_argument("--date",required=True); o.add_argument("--force",action="store_true")
    s=sub.add_parser("split"); s.add_argument("--date",required=True); s.add_argument("--section",default="Indian Express")
    i=sub.add_parser("ingest-json"); i.add_argument("--date",required=True)
    c=sub.add_parser("classify"); c.add_argument("--date")
    n=sub.add_parser("notes"); n.add_argument("--date",required=True)
    d=sub.add_parser("run-day", help="Process a PDF through notes in one command")
    d.add_argument("pdf", nargs="?", help="PDF path; defaults to the newest PDF in pdfs/")
    d.add_argument("--date", help="Article date (otherwise inferred from the filename or file date)")
    sub.add_parser("ingest-rss")
    sub.add_parser("eval-classifier")
    t=sub.add_parser("thread-agent"); t.add_argument("--article-id",type=int,required=True)
    v=sub.add_parser("verify"); v.add_argument("--date",required=True)
    q=sub.add_parser("make-questions"); q.add_argument("--date",required=True)
    args=p.parse_args()
    if args.command=="init-db":
        init_db(); print("Database initialized:",settings.resolve(settings.db_path))
    elif args.command=="ocr":
        ocr_pdf(args.pdf,args.date,args.force)
    elif args.command=="split":
        print("Inspect generated JSON before ingesting:",split_date(args.date,args.section))
    elif args.command=="ingest-json":
        print("Saved/skipped:",ingest_json(args.date))
    elif args.command=="classify":
        print("Classified:",classify_pending(args.date))
    elif args.command=="notes":
        print("Notes generated:",write_notes_for_date(args.date))
    elif args.command=="run-day":
        pdf, run_date = _resolve_run_day_input(args.pdf, args.date)
        print(f"Processing {pdf} for {run_date}")
        init_db()
        ocr_pdf(str(pdf), run_date)
        split_date(run_date)
        print("Ingestion:",ingest_json(run_date))
        print("Classified:",classify_pending(run_date))
        print("Notes:",write_notes_for_date(run_date))
    elif args.command=="ingest-rss":
        print(json.dumps(ingest_rss(),indent=2))
    elif args.command=="eval-classifier":
        print(json.dumps(evaluate_classifier(),indent=2,ensure_ascii=False))
    elif args.command=="thread-agent":
        print(json.dumps(thread_agent(args.article_id),indent=2,ensure_ascii=False))
    elif args.command=="verify":
        init_db()
        from .db import connect
        with connect() as con:
            ids=[r["article_id"] for r in con.execute("""
              SELECT n.article_id FROM notes n JOIN articles a ON a.id=n.article_id
              WHERE a.article_date=?""",(args.date,)).fetchall()]
        for article_id in ids:
            print(article_id,json.dumps(verification_agent(article_id),ensure_ascii=False))
    elif args.command=="make-questions":
        print("Questions generated:",adaptive_tester(args.date))

if __name__=="__main__": main()

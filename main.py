"""Command-line entry point for the document Q&A pipeline.

Typical run on a folder of PDFs:

    python main.py init-db
    python main.py ingest --folder data/pdfs --council-code DEMO --council-name "Millbrook Town Council"
    python main.py categorise
    python main.py chunk
    python main.py embed
    python main.py query --question "What grant did the council approve?"
"""
import argparse
import hashlib
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx"}


def _print_summary(title: str, summary: dict) -> None:
    print(title)
    for k, v in summary.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"    {kk}: {vv}")
        else:
            print(f"  {k}: {v}")


def cmd_init_db(args):
    from database.connection import init_db
    init_db()
    print("Schema, full-text index and HNSW vector index are ready.")


def cmd_ingest(args):
    """Register local files as documents and extract their text."""
    from database.connection import get_db
    from database.models import Council, File, Source
    from processor.document_builder import materialise_documents

    folder = Path(args.folder).resolve()
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not paths:
        raise SystemExit(f"No .pdf/.docx/.xlsx files in {folder}")

    added = 0
    with get_db() as db:
        council = db.query(Council).filter_by(council_code=args.council_code).one_or_none()
        if council is None:
            council = Council(
                council_code=args.council_code,
                council_name=args.council_name or args.council_code,
                council_type=args.council_type,
            )
            db.add(council)
            db.flush()

        source_url = folder.as_uri()
        source = db.query(Source).filter_by(source_url=source_url).one_or_none()
        if source is None:
            source = Source(council_id=council.council_id, source_url=source_url,
                            source_name=folder.name, source_type="local_folder")
            db.add(source)
            db.flush()

        for path in paths:
            url = path.as_uri()
            if db.query(File).filter_by(download_url=url).one_or_none():
                continue
            data = path.read_bytes()
            db.add(File(
                source_id=source.source_id,
                council_id=council.council_id,
                download_url=url,
                original_filename=path.name,
                storage_path=str(path),
                file_extension=path.suffix.lower().lstrip("."),
                file_size_bytes=len(data),
                file_hash_sha256=hashlib.sha256(data).hexdigest(),
                scrape_hints={"link_text": path.stem.replace("_", " ").replace("-", " ")},
            ))
            added += 1

    print(f"Registered {added} new file(s) from {folder}")
    _print_summary("Text extraction:", materialise_documents())


def cmd_categorise(args):
    from processor.categoriser import categorise_all_documents
    _print_summary("Categorisation complete:", categorise_all_documents(force=args.force))


def cmd_chunk(args):
    from processor.chunker import chunk_all_documents
    _print_summary("Chunking complete:", chunk_all_documents(
        council_code=args.council, document_type=args.type, force=args.force,
    ))


def cmd_embed(args):
    from retrieval.embeddings import backfill_embeddings
    _print_summary("Embedding complete:", backfill_embeddings(
        council_code=args.council, document_type=args.type,
        section_type=args.section_type, limit=args.limit, force=args.force,
    ))


def cmd_extract_intelligence(args):
    from processor.intelligence_document import extract_all_documents
    _print_summary("Document intelligence complete:", extract_all_documents(
        council_code=args.council, document_type=args.type,
        limit=args.limit, force=args.force,
    ))


def cmd_extract_section_intelligence(args):
    from processor.intelligence_section import extract_all_sections
    _print_summary("Section intelligence complete:", extract_all_sections(
        council_code=args.council, document_type=args.type,
        section_type=args.section_type or None, limit=args.limit, force=args.force,
    ))


def cmd_search(args):
    from retrieval.hybrid import hybrid_search
    hits = hybrid_search(
        query=args.query, council_code=args.council, document_type=args.type,
        rerank=not args.no_rerank, final_top_k=args.limit,
    )
    if not hits:
        print("No results.")
        return
    for i, h in enumerate(hits, start=1):
        print(f"\n[{i}] {h.council_name} — {h.document_title}")
        details = []
        if h.section_ref:
            details.append(f"ref={h.section_ref}")
        if h.section_title:
            details.append(f"title={h.section_title}")
        details.append(f"type={h.document_type}")
        details.append(f"rrf={h.rrf_score:.4f}")
        if h.rerank_score is not None:
            details.append(f"rerank={h.rerank_score:.3f}")
        print("    " + " | ".join(details))
        print("    " + h.section_text[:300].replace("\n", " ").strip() + "...")


def cmd_query(args):
    from retrieval.llm_query import answer_question
    result = answer_question(
        question=args.question, council_code=args.council,
        document_type=args.type, rerank=not args.no_rerank,
    )
    print()
    print("REFUSED:" if result.refused else f"ANSWER (confidence={result.confidence:.2f}):")
    print(f"  {result.answer}\n")
    if result.citations:
        print("CITATIONS:")
        for i, c in enumerate(result.citations, start=1):
            ref = f" (item {c.section_ref})" if c.section_ref else ""
            print(f"  [{i}] {c.council_name} — {c.document_title}{ref}")
            if c.snippet:
                print(f"      \"{c.snippet[:160]}...\"")
    print(f"\n({result.hits_considered} sections retrieved)")


def cmd_eval(args):
    from retrieval.eval import run_eval
    summary = run_eval(args.path)
    print(f"\nEval: {summary['passed']}/{summary['total']} passed ({summary['pass_rate']:.0%})\n")
    for r in summary["results"]:
        print(f"  {'[OK]' if r.passed else '[FAIL]'} {r.question[:80]}")
        if not r.passed and r.failure_reason:
            print(f"          {r.failure_reason}")


def main():
    parser = argparse.ArgumentParser(prog="clerk", description="Agentic RAG over council documents")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Create tables, pgvector extension, FTS and HNSW indexes")

    p = sub.add_parser("ingest", help="Register a folder of PDFs/DOCX/XLSX and extract text")
    p.add_argument("--folder", required=True)
    p.add_argument("--council-code", required=True, help="Short code used for filtering, e.g. DEMO")
    p.add_argument("--council-name", help="Display name used in citations")
    p.add_argument("--council-type", default="town_council")

    p = sub.add_parser("categorise", help="Rule-based document_type classification")
    p.add_argument("--force", action="store_true")

    def scoped(p):
        p.add_argument("--council", help="Limit to a council code")
        p.add_argument("--type", help="Limit to a document_type (e.g. minutes)")

    p = sub.add_parser("chunk", help="Split documents into minute items / headed sections / windows")
    scoped(p)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("embed", help="Embed sections with Gemini and store them in pgvector")
    scoped(p)
    p.add_argument("--section-type")
    p.add_argument("--limit", type=int)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("extract-intelligence", help="Gemini document-level summaries and tags")
    scoped(p)
    p.add_argument("--limit", type=int)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("extract-section-intelligence",
                       help="Gemini section-level decisions, actions, entities, amounts, dates")
    scoped(p)
    p.add_argument("--section-type", default="minute_item")
    p.add_argument("--limit", type=int)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("search", help="Hybrid retrieval (vector + full-text, RRF, optional rerank)")
    p.add_argument("--query", required=True)
    scoped(p)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--no-rerank", action="store_true")

    p = sub.add_parser("query", help="Question answering with citations")
    p.add_argument("--question", required=True)
    scoped(p)
    p.add_argument("--no-rerank", action="store_true")

    p = sub.add_parser("eval", help="Run the eval set and report pass/fail")
    p.add_argument("--path", help="Path to an eval JSON file (default: tests/eval_questions.json)")

    args = parser.parse_args()
    {
        "init-db": cmd_init_db,
        "ingest": cmd_ingest,
        "categorise": cmd_categorise,
        "chunk": cmd_chunk,
        "embed": cmd_embed,
        "extract-intelligence": cmd_extract_intelligence,
        "extract-section-intelligence": cmd_extract_section_intelligence,
        "search": cmd_search,
        "query": cmd_query,
        "eval": cmd_eval,
    }[args.command](args)


if __name__ == "__main__":
    main()

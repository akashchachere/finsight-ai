"""Ingest PDFs / text into pgvector.

    python -m rag.ingest data/docs/TCS.NS/annual_report_2024.pdf --symbol TCS.NS --doc-type annual_report
    python -m rag.ingest data/docs            # folder; sub-folder name = symbol (e.g. data/docs/TCS.NS/*.pdf)
    python -m rag.ingest --list
"""
import argparse
import logging
import re
import time
from pathlib import Path

from . import config, providers, store
from .chunker import chunk_pages
from .loader import SUPPORTED, file_sha256, load_document

log = logging.getLogger("rag.ingest")
TICKER = re.compile(r"^[A-Z0-9&\-]{1,15}(\.[A-Z]{1,3})?$")


def ingest_file(path: Path, embedder, symbol=None, doc_type="other", force=False) -> dict:
    sha = file_sha256(path)
    existing = store.document_exists(sha)
    if existing and not force:
        return {"file": path.name, "status": "skipped (already ingested)", "chunks": 0}
    if existing:
        store.delete_document(existing)

    title, pages = load_document(path)
    chunks = chunk_pages(pages, config.CHUNK_TOKENS, config.CHUNK_OVERLAP_TOKENS)
    if not chunks:
        return {"file": path.name, "status": "no extractable text", "chunks": 0}
    vectors = []
    for i in range(0, len(chunks), 32):
        vectors.extend(embedder.embed([c.text for c in chunks[i:i + 32]], kind="document"))
    store.add_document(symbol=symbol, title=title, doc_type=doc_type, source_path=str(path), sha256=sha,
                       n_pages=len(pages), chunks=chunks, vectors=vectors)
    return {"file": path.name, "status": "ingested", "chunks": len(chunks), "pages": len(pages)}


def _symbol_for(path: Path, given):
    if given:
        return given.upper()
    parent = path.parent.name
    return parent if TICKER.match(parent) else None


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--symbol")
    ap.add_argument("--doc-type", default="other",
                    choices=["annual_report", "earnings_call", "filing", "presentation", "other"])
    ap.add_argument("--force", action="store_true", help="re-ingest even if the file was seen before")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    store.ensure_tables()
    if args.list or not args.path:
        for d in store.list_documents():
            print(f"{d['id']:>3}  {str(d['symbol']):<12} {d['doc_type']:<14} {d['chunks']:>4} chunks  {d['title']}")
        return

    root = Path(args.path)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED)
    embedder = providers.get_embedder()
    t0 = time.time()
    total = 0
    for f in files:
        try:
            r = ingest_file(f, embedder, _symbol_for(f, args.symbol), args.doc_type, args.force)
            total += r["chunks"]
            log.info("%-40s %-28s chunks=%s", r["file"], r["status"], r["chunks"])
        except providers.RagError as e:
            log.error("%s: %s", f.name, e)
            break
        except Exception:
            log.exception("failed: %s", f)
    log.info("done: %d files, %d chunks in %.1fs", len(files), total, time.time() - t0)


if __name__ == "__main__":
    main()

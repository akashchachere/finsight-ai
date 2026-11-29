"""pgvector-backed storage: documents + chunks (vector + full-text)."""
import re

from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from etl.db import engine

from . import config

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    symbol      TEXT,
    title       TEXT NOT NULL,
    doc_type    TEXT,
    source_path TEXT,
    sha256      TEXT UNIQUE NOT NULL,
    n_pages     INT,
    ingested_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS doc_chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    content     TEXT NOT NULL,
    page_start  INT,
    page_end    INT,
    token_est   INT,
    embedding   vector(__DIM__) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (document_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON doc_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON doc_chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS idx_documents_symbol ON documents (symbol);
"""


def _vec(v) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def ensure_tables(dim: int | None = None):
    conn = engine.raw_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(SCHEMA.replace("__DIM__", str(dim or config.EMBED_DIM)))
        conn.commit()
    finally:
        conn.close()


def document_exists(sha: str) -> int | None:
    with engine.connect() as c:
        return c.execute(text("SELECT id FROM documents WHERE sha256 = :s"), {"s": sha}).scalar()


def delete_document(doc_id: int):
    with engine.begin() as c:
        c.execute(text("DELETE FROM documents WHERE id = :i"), {"i": doc_id})


def add_document(*, symbol, title, doc_type, source_path, sha256, n_pages, chunks, vectors) -> int:
    with engine.begin() as c:
        doc_id = c.execute(text("""
            INSERT INTO documents (symbol, title, doc_type, source_path, sha256, n_pages)
            VALUES (:symbol, :title, :doc_type, :source_path, :sha, :n_pages) RETURNING id"""),
            dict(symbol=symbol, title=title, doc_type=doc_type, source_path=source_path,
                 sha=sha256, n_pages=n_pages)).scalar()
        c.execute(text("""
            INSERT INTO doc_chunks (document_id, chunk_index, content, page_start, page_end, token_est, embedding)
            VALUES (:d, :i, :content, :ps, :pe, :tok, CAST(:emb AS vector))"""),
            [dict(d=doc_id, i=ch.index, content=ch.text, ps=ch.page_start, pe=ch.page_end,
                  tok=ch.token_est, emb=_vec(v)) for ch, v in zip(chunks, vectors, strict=True)])
    return doc_id


def count_chunks(symbol: str | None = None) -> int:
    """0 if the tables do not exist yet."""
    try:
        with engine.connect() as c:
            return c.execute(text("""
                SELECT COUNT(*) FROM doc_chunks k JOIN documents d ON d.id = k.document_id
                WHERE (CAST(:s AS text) IS NULL OR d.symbol = :s)"""), {"s": symbol}).scalar() or 0
    except ProgrammingError:
        return 0


def list_documents():
    with engine.connect() as c:
        rows = c.execute(text("""
            SELECT d.id, d.symbol, d.title, d.doc_type, d.n_pages, d.ingested_at, COUNT(k.id) AS chunks
            FROM documents d LEFT JOIN doc_chunks k ON k.document_id = d.id
            GROUP BY d.id ORDER BY d.id""")).mappings().all()
    return [dict(r) for r in rows]


_COLS = """k.id AS chunk_id, k.content, k.page_start, k.page_end,
           d.title, d.symbol, d.doc_type"""


def vector_search(qvec, k: int, symbol: str | None = None) -> list[dict]:
    with engine.connect() as c:
        rows = c.execute(text(f"""
            SELECT {_COLS}, 1 - (k.embedding <=> CAST(:q AS vector)) AS similarity
            FROM doc_chunks k JOIN documents d ON d.id = k.document_id
            WHERE (CAST(:s AS text) IS NULL OR d.symbol = :s)
            ORDER BY k.embedding <=> CAST(:q AS vector) LIMIT :k"""),
            {"q": _vec(qvec), "s": symbol, "k": k}).mappings().all()
    return [dict(r) for r in rows]


def keyword_search(question: str, k: int, symbol: str | None = None) -> list[dict]:
    terms = list(dict.fromkeys(re.findall(r"[a-z0-9]{3,}", question.lower())))[:12]   # sanitised -> safe tsquery
    if not terms:
        return []
    with engine.connect() as c:
        rows = c.execute(text(f"""
            SELECT {_COLS}, ts_rank_cd(k.tsv, q) AS rank
            FROM doc_chunks k JOIN documents d ON d.id = k.document_id,
                 to_tsquery('english', :tsq) q
            WHERE k.tsv @@ q AND (CAST(:s AS text) IS NULL OR d.symbol = :s)
            ORDER BY rank DESC LIMIT :k"""),
            {"tsq": " | ".join(terms), "s": symbol, "k": k}).mappings().all()
    return [dict(r) for r in rows]

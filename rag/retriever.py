"""Hybrid retrieval: pgvector cosine + Postgres full-text, fused with Reciprocal Rank Fusion."""
from . import config, store


def rrf(vector_hits: list[dict], keyword_hits: list[dict], top_k: int, k: int = 60) -> list[dict]:
    """Pure function. Score = sum 1/(k + rank) over both rankings."""
    scores, by_id = {}, {}
    for ranking in (vector_hits, keyword_hits):
        for rank, hit in enumerate(ranking, start=1):
            cid = hit["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            merged = by_id.setdefault(cid, {})
            merged.update({kk: vv for kk, vv in hit.items() if vv is not None})
    ranked = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [{**by_id[cid], "score": scores[cid]} for cid in ranked]


def retrieve(question: str, embedder, symbol: str | None = None, top_k: int | None = None, pool: int = 20):
    top_k = top_k or config.TOP_K
    qvec = embedder.embed([question], kind="query")[0]
    return rrf(store.vector_search(qvec, pool, symbol), store.keyword_search(question, pool, symbol), top_k)

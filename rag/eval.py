"""Retrieval evaluation (hit@k and MRR) on a small labelled question set.

    python -m rag.eval data/eval_questions.jsonl
Each line: {"question": "...", "symbol": "DEMO.NS" (optional), "expect": ["phrase that must appear in a retrieved chunk"]}
"""
import json
import sys

from . import config, providers, retriever


def evaluate(path: str, k: int | None = None) -> dict:
    k = k or config.TOP_K
    emb = providers.get_embedder()
    hits_at_k, rr, n = 0, 0.0, 0
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        q = json.loads(line)
        res = retriever.retrieve(q["question"], emb, q.get("symbol"), top_k=k)
        need = [e.lower() for e in q["expect"]]
        rank = next((i for i, h in enumerate(res, 1) if all(e in h["content"].lower() for e in need)), None)
        n += 1
        hits_at_k += rank is not None
        rr += 1 / rank if rank else 0.0
        print(f"{'HIT ' if rank else 'MISS'} rank={rank}  {q['question']}")
    return {"n": n, f"hit@{k}": hits_at_k / max(n, 1), "mrr": rr / max(n, 1)}


if __name__ == "__main__":
    print(evaluate(sys.argv[1]))

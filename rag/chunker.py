"""Sentence-aware chunking with overlap and page tracking.
Tokens are approximated as words / 0.75 (no tokenizer dependency)."""
import re
from dataclasses import dataclass

WORDS_PER_TOKEN = 0.75
MIN_WORDS = 30


@dataclass
class Chunk:
    index: int
    text: str
    page_start: int
    page_end: int

    @property
    def token_est(self) -> int:
        return round(len(self.text.split()) / WORDS_PER_TOKEN)


def normalise(text: str) -> list[str]:
    """PDF text -> list of clean paragraphs."""
    text = text.replace("\r", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)                 # de-hyphenate line breaks
    paras = re.split(r"\n\s*\n", text)
    return [re.sub(r"\s+", " ", p).strip() for p in paras if p.strip()]


def split_sentences(paragraph: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", paragraph)
    return [p.strip() for p in parts if p.strip()]


def _hard_split(sentence: str, max_words: int) -> list[str]:
    w = sentence.split()
    return [" ".join(w[i:i + max_words]) for i in range(0, len(w), max_words)]


def chunk_pages(pages: list[tuple[int, str]], target_tokens: int = 600, overlap_tokens: int = 80) -> list[Chunk]:
    target = max(50, int(target_tokens * WORDS_PER_TOKEN))
    overlap = int(overlap_tokens * WORDS_PER_TOKEN)

    def wc(s: str) -> int:
        return len(s.split())

    units: list[tuple[str, int]] = []
    for page, text in pages:
        for para in normalise(text):
            for sent in split_sentences(para):
                for piece in (_hard_split(sent, target) if wc(sent) > target else [sent]):
                    units.append((piece, page))

    chunks: list[Chunk] = []
    cur: list[tuple[str, int]] = []
    cur_words = fresh = 0

    def emit():
        chunks.append(Chunk(len(chunks), " ".join(s for s, _ in cur), cur[0][1], cur[-1][1]))

    for sent, page in units:
        w = wc(sent)
        if cur and cur_words + w > target:
            emit()
            tail, tw = [], 0
            for u in reversed(cur):                       # carry the last ~overlap words forward
                if tw + wc(u[0]) > overlap:
                    break
                tail.insert(0, u)
                tw += wc(u[0])
            cur, cur_words, fresh = tail, tw, 0
        cur.append((sent, page))
        cur_words += w
        fresh += 1
    if cur and fresh:
        emit()

    if len(chunks) > 1 and len(chunks[-1].text.split()) < MIN_WORDS:   # fold a tiny tail into the previous chunk
        last = chunks.pop()
        prev = chunks[-1]
        chunks[-1] = Chunk(prev.index, prev.text + " " + last.text, prev.page_start, last.page_end)
    return chunks

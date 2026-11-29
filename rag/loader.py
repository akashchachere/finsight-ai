"""Read PDFs / text files into (page_number, text) pairs."""
import hashlib
import logging
import re
from pathlib import Path

log = logging.getLogger("rag.loader")
SUPPORTED = {".pdf", ".txt", ".md"}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _pretty(stem: str) -> str:
    return re.sub(r"[_\-]+", " ", stem).strip().title()


def load_document(path: Path) -> tuple[str, list[tuple[int, str]]]:
    """Returns (title, [(page_no, text), ...]) with empty pages dropped."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader  # lazy: the API image does not need it
        reader = PdfReader(str(path))
        meta_title = (getattr(reader.metadata, "title", None) or "").strip() if reader.metadata else ""
        pages = [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
        title = meta_title if len(meta_title) > 3 else _pretty(path.stem)
    elif ext in (".txt", ".md"):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        pages = [(i + 1, t) for i, t in enumerate(raw.split("\f"))]
        title = _pretty(path.stem)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    pages = [(n, t) for n, t in pages if t.strip()]
    if sum(len(t) for _, t in pages) < 200:
        log.warning("%s has almost no extractable text (scanned PDF? it needs OCR first)", path.name)
    return title, pages

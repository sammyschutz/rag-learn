"""Stage 1 (part a): load documents and split them into chunks.

Chunking is the single biggest lever on RAG quality. This uses a simple
paragraph-packing strategy: pack whole paragraphs together until a chunk
reaches the target size, then start a new chunk — carrying the last few
paragraphs forward so adjacent chunks overlap and context isn't lost at the seams.
"""
import logging
import re
from pathlib import Path

log = logging.getLogger("rag.chunking")

# Plain-text formats we know how to read. (PDFs need a parser — see README.)
SUFFIXES = {".txt", ".md", ".markdown"}


def load_documents(docs_dir: str) -> list[tuple[str, str]]:
    """Return [(relative_source_path, text), ...] for every supported file."""
    base = Path(docs_dir)
    docs: list[tuple[str, str]] = []
    for path in sorted(base.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="ignore")
            rel = str(path.relative_to(base))
            log.debug("[LOAD] %s (%d chars)", rel, len(text))
            docs.append((rel, text))
    return docs


def chunk_text(text: str, size: int, overlap_paras: int) -> list[str]:
    """Pack paragraphs into ~`size`-char chunks, overlapping by `overlap_paras`."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks: list[str] = []
    current: list[str] = []
    length = 0
    new_since_flush = 0  # so we don't emit a trailing chunk made only of overlap

    for para in paragraphs:
        current.append(para)
        length += len(para)
        new_since_flush += 1
        if length >= size:
            chunks.append("\n\n".join(current))
            current = current[-overlap_paras:] if overlap_paras else []
            length = sum(len(p) for p in current)
            new_since_flush = 0

    if new_since_flush > 0 and current:
        chunks.append("\n\n".join(current))
    return chunks

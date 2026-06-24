"""Logging setup so you can trace every stage of the pipeline.

INFO (default) shows the stage-by-stage flow. Set RAG_LOG_LEVEL=DEBUG in .env to
also see full chunk text and the exact prompt sent to Claude.
"""
import logging
import os


def setup_logging() -> None:
    level = os.getenv("RAG_LOG_LEVEL", "INFO").upper()
    # Keep the ROOT logger quiet so third-party libraries (chromadb, httpcore,
    # huggingface_hub, …) don't flood the output, then turn up only OUR loggers.
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)-5s | %(name)-12s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("rag").setLevel(level)  # rag.pipeline / rag.store / rag.chunking


def preview(text: str, n: int = 80) -> str:
    """One-line snippet of a chunk, for readable logs."""
    s = " ".join(text.split())
    return s[:n] + ("…" if len(s) > n else "")

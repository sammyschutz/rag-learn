"""The RAG pipeline: ties retrieve + augment + generate together.

This module depends only on the `VectorStore` and `Generator` interfaces — never
on Chroma or Anthropic directly. Every stage logs what it's doing so you can follow.
"""
import logging

from .chunking import chunk_text, load_documents
from .config import CHUNK_SIZE, OVERLAP_PARAS, TOP_K
from .generate import Generator
from .logs import preview
from .store import Hit, VectorStore

log = logging.getLogger("rag.pipeline")

PROMPT_TEMPLATE = """You are a study assistant. Answer the question using ONLY the \
context below. If the context doesn't contain the answer, say "I don't have that in \
my notes." Cite the chunks you used by their [source#chunk] tags.

Context:
{context}

Question: {question}"""


class RAG:
    def __init__(self, store: VectorStore, generator: Generator | None = None):
        self.store = store
        self.gen = generator  # only needed for ask(); indexing doesn't generate

    # --- Stage 1: index ---------------------------------------------------
    def index(self, docs_dir: str) -> int:
        """(Re)build the index from scratch. Returns the number of chunks stored."""
        log.info("[INDEX] resetting collection for a clean rebuild")
        self.store.reset()

        ids, documents, metadatas = [], [], []
        docs = load_documents(docs_dir)
        log.info("[INDEX] loaded %d document(s) from '%s/'", len(docs), docs_dir)

        for source, text in docs:
            chunks = chunk_text(text, CHUNK_SIZE, OVERLAP_PARAS)
            log.info("[INDEX] %s: %d chars -> %d chunk(s)", source, len(text), len(chunks))
            for i, chunk in enumerate(chunks):
                ids.append(f"{source}::{i}")
                documents.append(chunk)
                metadatas.append({"source": source, "chunk": i})
                log.debug("[INDEX]   chunk %s#%d (%d chars): %s",
                          source, i, len(chunk), preview(chunk))

        if documents:
            log.info("[INDEX] embedding + storing %d chunk(s) with the local model…",
                     len(documents))
            self.store.add(ids, documents, metadatas)
        log.info("[INDEX] done — store now holds %d chunk(s)", self.store.count())
        return len(documents)

    # --- Stage 2: retrieve ------------------------------------------------
    def retrieve(self, question: str, k: int = TOP_K) -> list[Hit]:
        return self.store.query(question, k)

    # --- Stages 3 + 4: augment + generate ---------------------------------
    def ask(self, question: str, k: int = TOP_K) -> dict:
        if self.gen is None:
            raise RuntimeError("RAG.ask needs a generator — construct RAG(store, generator).")

        log.info("[RETRIEVE] question: %r", question)
        hits = self.retrieve(question, k)
        log.info("[RETRIEVE] top %d chunk(s) by similarity (lower distance = closer):",
                 len(hits))
        for rank, (doc, meta, dist) in enumerate(hits, 1):
            log.info("[RETRIEVE]   %d. %s#%s  distance=%.3f | %s",
                     rank, meta["source"], meta["chunk"], dist, preview(doc))

        context = "\n\n".join(
            f"[{m['source']}#{m['chunk']}]\n{doc}" for doc, m, _ in hits
        )
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        log.info("[AUGMENT] built prompt: %d chunk(s) of context, %d chars total",
                 len(hits), len(prompt))
        log.debug("[AUGMENT] full prompt sent to the model:\n%s", prompt)

        log.info("[GENERATE] calling the LLM (%s)…", self.gen.name)
        answer, usage = self.gen.complete(prompt)
        log.info("[GENERATE] done — stop=%s, tokens in=%s out=%s",
                 usage.get("stop"), usage.get("in"), usage.get("out"))
        return {"answer": answer, "sources": hits, "usage": usage}

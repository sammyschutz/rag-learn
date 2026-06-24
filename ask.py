"""Ask questions against the indexed documents.

    python ask.py "what is RAG?"     # one-shot
    python ask.py                     # interactive loop
"""
import os
import sys

from rag.config import BACKEND, COLLECTION_NAME, DB_PATH, EMBED_MODEL
from rag.generate import make_generator
from rag.logs import setup_logging
from rag.pipeline import RAG
from rag.store import ChromaStore


def run(rag: RAG, question: str) -> None:
    result = rag.ask(question)

    print("\n=== ANSWER ===")
    print(result["answer"])

    print("\nsources used:")
    for _doc, meta, distance in result["sources"]:
        print(f"  - {meta['source']}#{meta['chunk']}  (distance {distance:.3f})")

    usage = result["usage"]
    print(f"\ntokens: in={usage.get('in')} out={usage.get('out')}")


def main() -> None:
    setup_logging()

    # The Claude backend needs a key; the local Ollama backend does not. Fail early
    # with a clear message instead of a deep SDK traceback at the [GENERATE] stage.
    if BACKEND == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "No ANTHROPIC_API_KEY found — the Claude backend can't run.\n"
            "Either add your key to a .env file in this folder:\n"
            "    echo 'ANTHROPIC_API_KEY=sk-ant-...your real key...' > .env\n"
            "or switch to a local model (no key needed):\n"
            "    echo 'RAG_BACKEND=ollama' >> .env   # then: ollama pull llama3.2\n"
            "(Indexing and retrieval work without a key — only generation needs one.)"
        )
        return

    store = ChromaStore(DB_PATH, COLLECTION_NAME, EMBED_MODEL)
    rag = RAG(store, make_generator())

    if store.count() == 0:
        print("The index is empty. Build it first:  python index.py")
        return

    question = " ".join(sys.argv[1:]).strip()
    if question:
        run(rag, question)
        return

    print("RAG ready. Ask a question (Ctrl-D or Ctrl-C to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question:
            run(rag, question)


if __name__ == "__main__":
    main()

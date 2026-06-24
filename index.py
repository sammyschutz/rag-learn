"""Build (or rebuild) the vector index from the documents in DOCS_DIR.

    python index.py
"""
from rag.config import COLLECTION_NAME, DB_PATH, DOCS_DIR, EMBED_MODEL
from rag.logs import setup_logging
from rag.pipeline import RAG
from rag.store import ChromaStore


def main() -> None:
    setup_logging()
    store = ChromaStore(DB_PATH, COLLECTION_NAME, EMBED_MODEL)
    rag = RAG(store)
    n = rag.index(DOCS_DIR)
    print(f"\nIndexed {n} chunks from '{DOCS_DIR}/' into '{COLLECTION_NAME}' at {DB_PATH}/")
    if n == 0:
        print("No documents found. Add .txt/.md files to the docs/ folder and re-run.")


if __name__ == "__main__":
    main()

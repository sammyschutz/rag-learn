"""Agentic RAG: the MODEL decides whether to retrieve, via a search_docs tool.

Contrast with ask.py (always-on RAG, which retrieves before every answer). Here we
hand the model a tool and let it choose:
  - notes question      -> it calls search_docs, then answers from the results
  - general knowledge    -> it answers directly, no retrieval
  - nothing relevant     -> it says it doesn't have it

    python ask_agentic.py "what are the 4 stages of rag?"
    python ask_agentic.py "what is 2 + 2?"
"""
import logging
import os
import sys

from rag.config import BACKEND, COLLECTION_NAME, DB_PATH, EMBED_MODEL, TOP_K
from rag.generate import make_generator
from rag.logs import preview, setup_logging
from rag.store import ChromaStore

log = logging.getLogger("rag.agentic")

# Normalized tool spec — generate.py adapts this to Claude or Ollama's format.
# The description is HOW the model "knows" when to use it: be prescriptive.
SEARCH_TOOL = {
    "name": "search_docs",
    "description": (
        "Search the user's personal indexed notes for relevant passages. "
        "Call this whenever the question might be answered by the user's documents "
        "or asks about specific facts you are not certain of. Do NOT call it for "
        "general knowledge you already know (basic math, common facts)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search the notes for."}
        },
        "required": ["query"],
    },
}

SYSTEM = (
    "You are a study assistant with a search_docs tool over the user's notes. "
    "Decide per question whether to search. If you search and get relevant passages, "
    "answer from them and cite [source#chunk] tags. If the search returns nothing "
    "relevant, say you don't have it in the notes. Answer general-knowledge questions "
    "directly without searching."
)


def main() -> None:
    setup_logging()

    if BACKEND == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
        print("No ANTHROPIC_API_KEY. Add it to .env, or set RAG_BACKEND=ollama for local.")
        return

    store = ChromaStore(DB_PATH, COLLECTION_NAME, EMBED_MODEL)
    if store.count() == 0:
        print("The index is empty. Build it first:  python index.py")
        return
    gen = make_generator()

    # The tool implementation: this is the actual retrieval, run only when the model asks.
    def execute(name: str, args: dict) -> str:
        if name != "search_docs":
            return f"Unknown tool: {name}"
        query = args.get("query", "")
        log.info("[SEARCH] running retrieval for query=%r", query)
        hits = store.query(query, TOP_K)
        for rank, (doc, m, dist) in enumerate(hits, 1):
            log.info("[SEARCH]   %d. %s#%s distance=%.3f | %s",
                     rank, m["source"], m["chunk"], dist, preview(doc))
        if not hits:
            return "No matching passages found in the notes."
        return "\n\n".join(
            f"[{m['source']}#{m['chunk']}] (distance {dist:.3f})\n{doc}" for doc, m, dist in hits
        )

    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('usage: python ask_agentic.py "your question"')
        return

    result = gen.agentic(question, [SEARCH_TOOL], execute, SYSTEM)

    print("\n=== ANSWER ===")
    print(result["answer"])
    print(f"\nsearch_docs calls the model decided to make: {len(result['steps'])}")
    for s in result["steps"]:
        print(f"  - search_docs(query={s['args'].get('query')!r})")
    u = result["usage"]
    print(f"\ntokens: in={u.get('in')} out={u.get('out')}")


if __name__ == "__main__":
    main()

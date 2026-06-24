# rag-learn

A minimal, readable RAG (Retrieval-Augmented Generation) system for learning.
Uses **Chroma** (embedded, free, on-disk) for vectors and **Claude** for
generation. The vector store sits behind a small interface so you can swap in a
hosted database later without touching the rest of the code.

## The four stages, mapped to files

```
1. INDEX     docs/ → chunk → embed → store      rag/chunking.py + rag/store.py
2. RETRIEVE  question → nearest chunks           rag/store.py (query)
3. AUGMENT   chunks → prompt                     rag/pipeline.py (PROMPT_TEMPLATE)
4. GENERATE  prompt → Claude answers             rag/pipeline.py (ask)
```

## Setup

```bash
cd ~/rag-learn
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then put your real ANTHROPIC_API_KEY in .env
```

The first run downloads the local embedding model (`all-MiniLM-L6-v2`, ~80 MB).
Indexing does **not** need an API key; only `ask.py` (generation) does.

## Use

```bash
# 1. Build the index from everything in docs/
python index.py

# 2. Ask questions
python ask.py "what are the four stages of RAG?"
python ask.py                 # no argument → interactive loop
```

Each answer prints the source chunks it used (with similarity distances) and the
token counts for the request — so you can watch cost and retrieval behavior.

## Add your own knowledge

Drop `.txt` / `.md` files into `docs/` (subfolders are fine) and re-run
`python index.py`. PDFs aren't supported yet — add `pypdf` and a branch in
`rag/chunking.load_documents` to extract their text.

## Knobs to experiment with

All overridable in `.env` (see `.env.example`):

- `RAG_CHUNK_SIZE` / `RAG_OVERLAP_PARAS` — chunking is the biggest quality lever.
- `RAG_TOP_K` — how many chunks to retrieve. More context vs. more noise/tokens.
- `RAG_GEN_MODEL` — `claude-opus-4-8` (default) or `claude-haiku-4-5` (cheap).
- `RAG_EMBED_MODEL` — try a larger sentence-transformers model for better retrieval.

## Transitioning to a hosted vector DB

The pipeline only ever calls four methods (`reset`, `add`, `query`, `count`) —
the `VectorStore` protocol in `rag/store.py`. To move to a hosted DB (e.g.
Qdrant, which has a free cloud tier and a local Docker mode), write one new class
implementing that protocol and point `index.py` / `ask.py` at it. Nothing in
`chunking.py` or `pipeline.py` changes.

Sketch:

```python
# rag/store_qdrant.py   (pip install qdrant-client sentence-transformers)
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

class QdrantStore:
    def __init__(self, url, api_key, collection, embed_model):
        self.client = QdrantClient(url=url, api_key=api_key)
        self.embedder = SentenceTransformer(embed_model)  # we embed ourselves here
        self.collection = collection

    def reset(self):
        dim = self.embedder.get_sentence_embedding_dimension()
        self.client.recreate_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )

    def add(self, ids, documents, metadatas):
        vectors = self.embedder.encode(documents, normalize_embeddings=True)
        self.client.upsert(self.collection, points=[
            models.PointStruct(id=i, vector=v.tolist(), payload={**m, "text": d})
            for i, (v, d, m) in enumerate(zip(vectors, documents, metadatas))
        ])

    def query(self, text, k):
        qv = self.embedder.encode([text], normalize_embeddings=True)[0]
        hits = self.client.search(self.collection, query_vector=qv.tolist(), limit=k)
        return [(h.payload["text"], h.payload, 1 - h.score) for h in hits]

    def count(self):
        return self.client.count(self.collection).count
```

Then in `index.py`/`ask.py`, swap `ChromaStore(...)` for `QdrantStore(...)`.
```

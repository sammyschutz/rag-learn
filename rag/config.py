"""Central settings. Everything is overridable via environment variables / .env."""
import os

from dotenv import load_dotenv

load_dotenv()  # read .env into the environment before anything else uses these

# Where your source documents live, and where the Chroma DB is persisted.
DOCS_DIR = os.getenv("RAG_DOCS_DIR", "docs")
DB_PATH = os.getenv("RAG_DB_PATH", "chroma_db")
COLLECTION_NAME = "knowledge"

# Embedding model runs locally via sentence-transformers (downloaded on first use).
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "all-MiniLM-L6-v2")

# Generation backend: "claude" (API, needs a key) or "ollama" (local, free, offline).
BACKEND = os.getenv("RAG_BACKEND", "claude").lower()

# Claude settings. Default to Opus 4.8; set RAG_GEN_MODEL=claude-haiku-4-5
# (cheaper: $1/$5 per 1M tokens) while you iterate on chunking/retrieval.
GEN_MODEL = os.getenv("RAG_GEN_MODEL", "claude-opus-4-8")

# Ollama settings (used when RAG_BACKEND=ollama). Pull the model first:
#   ollama pull llama3.2
OLLAMA_MODEL = os.getenv("RAG_OLLAMA_MODEL", "llama3.2")
OLLAMA_HOST = os.getenv("RAG_OLLAMA_HOST", "http://localhost:11434")

# Chunking + retrieval knobs — the levers that most affect answer quality.
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "800"))      # target characters per chunk
OVERLAP_PARAS = int(os.getenv("RAG_OVERLAP_PARAS", "1"))  # paragraphs of overlap between chunks
TOP_K = int(os.getenv("RAG_TOP_K", "4"))                 # chunks retrieved per question

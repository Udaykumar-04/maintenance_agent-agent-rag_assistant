"""Central settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# "ollama"  = real local LLM + real embeddings (the intended mode)
# "offline" = no model needed: keyword rules + word-hashing search (demo/testing only)
MODE = os.getenv("APP_MODE", "cloud").strip().lower()
if MODE not in ("ollama", "cloud", "offline"):
    raise ValueError(f"APP_MODE must be 'ollama', 'cloud', or 'offline', got {MODE!r}")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-instant")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

DB_PATH = Path(os.getenv("DB_PATH", ROOT / "data" / "maintenance.db"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "data" / "chroma"))
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT / "documents"))

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))        # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))   # characters
TOP_K = int(os.getenv("TOP_K", "3"))
# Chunks scoring below this cosine similarity are ignored. The right value depends
# on the embedding model, so calibrate it with `python evaluate.py`.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.45" if MODE == "ollama" else "0.15"))

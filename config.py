# config.py
# ─────────────────────────────────────────────────────────────────────
# Single source of truth for all SecondSelf constants.
# Every module imports from here — never hard-code paths or settings
# inside individual scripts.
# ─────────────────────────────────────────────────────────────────────

from pathlib import Path
from dotenv import load_dotenv
import os

# Load .env file if it exists (safe no-op if missing)
load_dotenv()


# ── Directory Paths ───────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent        # project root
RAW_DIR    = BASE_DIR / "raw"             # Week 1: raw captures
WIKI_DIR   = BASE_DIR / "wiki"            # Week 2: classified + linked notes
EMBED_DIR  = BASE_DIR / "embeddings"      # Week 2.2: vector store
GRAPH_PATH = BASE_DIR / "graph.json"      # Week 3: exported graph
TMPL_DIR   = BASE_DIR / "templates"       # Week 3: HTML templates


# ── LLM (Groq) ────────────────────────────────────────────────────────

GROQ_API_KEY  = os.getenv("GROQ_API_KEY")
GROQ_MODEL    = "llama-3.1-8b-instant"    # free tier, fast, JSON mode
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


# ── Embeddings (BGE) ──────────────────────────────────────────────────
#
# Model options:
#   BAAI/bge-base-en-v1.5  — 768-dim, best accuracy  (~440 MB download)
#   BAAI/bge-small-en-v1.5 — 384-dim, faster startup (~130 MB download)
#
# BGE encoding rules:
#   • Note-to-note similarity (link.py)  → plain text, NO prefix (symmetric)
#   • Query-to-note retrieval  (ask.py)  → prepend BGE_QUERY_INSTR (asymmetric)

EMBED_MODEL     = "BAAI/bge-base-en-v1.5"
EMBED_INDEX     = EMBED_DIR / "index.pkl"
BGE_QUERY_INSTR = "Represent this sentence for searching relevant passages: "


# ── Linking ───────────────────────────────────────────────────────────

LINK_THRESHOLD = 0.70   # cosine similarity cut-off (lower → more links)
LINK_TOP_K     = 5      # max related notes inserted per note


# ── RAG (ask.py) ──────────────────────────────────────────────────────

RAG_TOP_K      = 5      # notes retrieved per question
RAG_MAX_TOKENS = 3000   # max context tokens sent to LLM


# ── PARA Categories ───────────────────────────────────────────────────

PARA_CATEGORIES = ["Projects", "Areas", "Resources", "Archives"]


# ── Bootstrap: ensure core directories exist on import ───────────────

for _dir in [RAW_DIR, WIKI_DIR, EMBED_DIR, TMPL_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

for _cat in PARA_CATEGORIES:
    (WIKI_DIR / _cat).mkdir(parents=True, exist_ok=True)

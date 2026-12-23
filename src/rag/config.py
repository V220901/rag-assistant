"""All the knobs in one place. In Phase 5 you will change ONE of these
(e.g. CHUNK_SIZE) and re-measure Recall@k."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
# __file__ - this file own location ...\rag-assistant\src\rag\config.py
#path() - convert to python obj - same, but now it has folder tools
#.resolve()  full path from C:\ down - make it absolute path
#...\rag-assistant\src\rag  first parent
#...\rag-assistant\src -- going up to root folder
RAW_DIR = ROOT / "data" / "raw"          # PDFs live in raw/<role>/file.pdf
QDRANT_PATH = ROOT / "qdrant_data"       # vector DB stored on disk here
COLLECTION = "docs"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 800       # characters per chunk
CHUNK_OVERLAP = 150    # characters shared between neighbouring chunks
TOP_K = 5

# "dense" = vector search only (baseline). "hybrid" = vectors + keyword (BM25).
# This is the ONE change we measure with Recall@k.
RETRIEVAL_MODE = "hybrid"
LLM_MODEL = "claude-haiku-5-5"     # used with ANTHROPIC_API_KEY
GROQ_MODEL = "openai/gpt-oss-120b"  # used with GROQ_API_KEY (has a free plan)

# Role-based access: which document folders each user role may read.
ROLE_ACCESS = {
    "public": ["public"],
    "hr": ["public", "hr"],
    "admin": ["public", "hr", "admin"],
}

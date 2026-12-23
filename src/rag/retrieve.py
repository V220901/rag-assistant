"""Retrieval with role-based access, in two modes:

  dense  : vector (meaning) search only. This is the baseline.
  hybrid : vector search + BM25 keyword search, merged with
           Reciprocal Rank Fusion (RRF).

Run:  python src/rag/retrieve.py hr "how many sick days do I get?"
"""
import atexit
import re
import sys
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

POOL = 20    # candidates taken from each search before merging
RRF_K = 60   # standard RRF constant

_embedder = None
_client = None
_bm25_cache = {}  # role -> (BM25 index, points)


def get_client():
    """On-disk Qdrant allows only one open client, so everyone shares this one."""
    global _client
    if _client is None:
        _client = QdrantClient(path=str(config.QDRANT_PATH))
        atexit.register(_client.close)  # close cleanly before Python shuts down
    return _client


def tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


def role_filter(user_role: str):
    if user_role not in config.ROLE_ACCESS:
        raise ValueError(f"unknown role: {user_role}")
    return models.Filter(must=[models.FieldCondition(
        key="role", match=models.MatchAny(any=config.ROLE_ACCESS[user_role]))])


def dense_search(query: str, user_role: str, k: int):
    global _embedder
    _embedder = _embedder or TextEmbedding(config.EMBED_MODEL)
    q_vec = next(iter(_embedder.embed([query]))).tolist()
    return get_client().query_points(config.COLLECTION, query=q_vec,
                                     query_filter=role_filter(user_role), limit=k).points


def keyword_search(query: str, user_role: str, k: int):
    if user_role not in _bm25_cache:
        points, offset = [], None
        while True:  # read every chunk this role may see, page by page
            batch, offset = get_client().scroll(
                config.COLLECTION, scroll_filter=role_filter(user_role),
                limit=500, offset=offset, with_payload=True)
            points += batch
            if offset is None:
                break
        index = BM25Okapi([tokenize(p.payload["text"]) for p in points]) if points else None
        _bm25_cache[user_role] = (index, points)
    index, points = _bm25_cache[user_role]
    if index is None:
        return []
    scores = index.get_scores(tokenize(query))
    best = sorted(range(len(points)), key=lambda i: scores[i], reverse=True)[:k]
    return [points[i] for i in best if scores[i] > 0]


def search(query: str, user_role: str, k: int = config.TOP_K, mode: str = None):
    """Return up to k chunk payloads this role is ALLOWED to see.
    The role filter is applied in BOTH searches, so forbidden chunks are
    never retrieved."""
    mode = mode or config.RETRIEVAL_MODE
    if mode == "dense":
        return [p.payload for p in dense_search(query, user_role, k)]
    fused, payloads = {}, {}
    for results in (dense_search(query, user_role, POOL),
                    keyword_search(query, user_role, POOL)):
        for rank, p in enumerate(results, 1):
            fused[p.id] = fused.get(p.id, 0) + 1 / (RRF_K + rank)
            payloads[p.id] = p.payload
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    return [payloads[i] for i in top]


if __name__ == "__main__":
    role, question = sys.argv[1], " ".join(sys.argv[2:])
    for rank, p in enumerate(search(question, role), 1):
        print(f"[{rank}] {p['file']} p.{p['page']} (role={p['role']})")
        print(f"    {p['text'][:160]}...")

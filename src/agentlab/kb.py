"""Knowledge base the workers search: the SkinAI corpus (91 Wikipedia chunks on six skin conditions).

Dense retrieval with all-mpnet-base-v2, the same setup as SkinAI. In the SkinAI retrieval eval, dense
beat BM25, hybrid and reranking once the query named the condition, and the planner's sub-questions
always name their condition.

Wikipedia text is CC BY-SA 4.0; each chunk keeps its source URL.
"""

import glob
import json
import threading
from pathlib import Path

import numpy as np

KB_DIR = Path(__file__).resolve().parents[2] / "data" / "kb"
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
TOP_K = 3


class KnowledgeBase:
    def __init__(self, top_k: int = TOP_K):
        from sentence_transformers import SentenceTransformer  # slow import; only when the real KB is used
        self.chunks = [c for f in sorted(glob.glob(str(KB_DIR / "*.json"))) for c in json.load(open(f))]
        self.model = SentenceTransformer(EMBED_MODEL)
        cache = KB_DIR / "embeddings.npy"
        if cache.exists() and np.load(cache).shape[0] == len(self.chunks):
            self.emb = np.load(cache)
        else:
            self.emb = self.model.encode([c["content"] for c in self.chunks], normalize_embeddings=True)
            np.save(cache, self.emb)
        self.top_k = top_k
        self._lock = threading.Lock()  # parallel workers share one embedding model

    def search(self, query: str, k: int | None = None) -> list[dict]:
        with self._lock:
            q = self.model.encode([query], normalize_embeddings=True)[0]
        top = np.argsort(-self.emb @ q)[: k or self.top_k]
        return [{"url": f"{self.chunks[i]['url']}#chunk{self.chunks[i]['chunk_index']}",
                 "content": self.chunks[i]["content"]} for i in top]

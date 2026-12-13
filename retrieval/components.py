"""LangChain parts: embeddings (dense + our BM25), Qdrant hybrid stores, reranker.
The models run on Cloudflare Workers AI (free tier) when CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN
are set, otherwise locally."""

from __future__ import annotations

import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import httpx
from langchain_community.cross_encoders.base import BaseCrossEncoder
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from langchain_qdrant.sparse_embeddings import SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "embedding"))
from sparse import doc_vector, query_vector, tokens  # noqa: E402

EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"
RERANK_TASK = "Given a question about US employment-based immigration, retrieve legal text that helps answer it"
# Same text the local model adds to questions (its "query" prompt), so API vectors match those in Qdrant
QUERY_PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
CF_EMBED = "@cf/qwen/qwen3-embedding-0.6b"   # same model as the vectors in Qdrant
CF_RERANK = "@cf/baai/bge-reranker-base"     # Qwen3-Reranker is not on Cloudflare
CF_RERANK_CHARS = 2000                       # bge-reranker-base reads about 512 tokens


class BM25Sparse(SparseEmbeddings):
    """Our BM25 as LangChain sparse embeddings; Qdrant adds IDF."""

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        avg = sum(len(tokens(t)) for t in texts) / max(len(texts), 1)
        return [SparseVector(indices=i, values=v) for i, v in (doc_vector(t, avg) for t in texts)]

    def embed_query(self, text: str) -> SparseVector:
        i, v = query_vector(text)
        return SparseVector(indices=i, values=v)


class CachedQuery(Embeddings):
    """Embed each question once, though it is searched several times."""

    def __init__(self, inner: Embeddings):
        self.inner = inner
        self._query = lru_cache(maxsize=64)(inner.embed_query)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._query(text)


class QwenReranker(BaseCrossEncoder):
    """Qwen3 reranker; scores 0-1."""

    def __init__(self, device: str | None = None):
        import torch
        from sentence_transformers import CrossEncoder

        gpu = torch.cuda.is_available() if device is None else device == "cuda"
        self.model = CrossEncoder(RERANK_MODEL, max_length=1024, prompts={"task": RERANK_TASK},
                                  default_prompt_name="task", activation_fn=torch.nn.Sigmoid(),
                                  model_kwargs={"torch_dtype": torch.float16} if gpu else {})

    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        if not text_pairs:
            return []
        return [float(s) for s in self.model.predict(text_pairs, batch_size=16)]


def dense_embeddings(device: str | None = None) -> Embeddings:
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings

    gpu = torch.cuda.is_available() if device is None else device == "cuda"
    return CachedQuery(HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cuda" if gpu else "cpu",
                      "model_kwargs": {"torch_dtype": torch.float16} if gpu else {}},
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True, "prompt_name": "query"},  # Qwen3 query prompt
    ))


# --- Models on Cloudflare Workers AI (free: 10,000 neurons a day) ---

class Cloudflare:
    """Calls /ai/run/<model>, with retries on rate limits and server errors."""

    def __init__(self, account_id: str, token: str):
        self.base = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/"
        self.headers = {"Authorization": f"Bearer {token}"}

    def run(self, model: str, payload: dict, tries: int = 4) -> dict:
        for attempt in range(tries):
            r = httpx.post(self.base + model, json=payload, headers=self.headers, timeout=60)
            if r.status_code < 400:
                return r.json()["result"]
            if r.status_code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise RuntimeError(f"Cloudflare {model} error {r.status_code}: {r.text[:200]}")
            time.sleep(2 ** attempt)


class CloudflareEmbeddings(Embeddings):
    """Qwen3-Embedding-0.6B; unit-length vectors like the local model, questions get the same prompt."""

    def __init__(self, cf: Cloudflare):
        self.cf = cf

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for i in range(0, len(texts), 32):
            for v in self.cf.run(CF_EMBED, {"text": texts[i:i + 32]})["data"]:
                n = math.sqrt(sum(x * x for x in v)) or 1.0
                out.append([x / n for x in v])
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([QUERY_PROMPT + text])[0]


class CloudflareReranker(BaseCrossEncoder):
    """bge-reranker-base; scores 0-1. Numbers from the 83-question test: cutoff 0.5 got 78/83 answer/decline
    right; scores bunch at 0.95-0.999, so no precedent/restating nudges."""
    min_score, precedent_edge, restating_penalty = 0.5, 0.0, 0.0

    def __init__(self, cf: Cloudflare):
        self.cf = cf

    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        if not text_pairs:
            return []
        by_query: dict[str, list[int]] = {}
        for i, (q, _) in enumerate(text_pairs):
            by_query.setdefault(q, []).append(i)
        scores = [0.0] * len(text_pairs)
        for q, idx in by_query.items():  # one call per question
            ctx = [{"text": text_pairs[i][1][:CF_RERANK_CHARS]} for i in idx]
            got = self.cf.run(CF_RERANK, {"query": q, "contexts": ctx, "top_k": len(ctx)})["response"]
            if len(got) != len(ctx):
                raise RuntimeError(f"reranker returned {len(got)} scores for {len(ctx)} documents")
            for row in got:  # sorted by score; "id" is the position we sent
                scores[idx[row["id"]]] = float(row["score"])
        return scores


def models() -> tuple[Embeddings, BaseCrossEncoder]:
    """(dense embeddings, reranker): Cloudflare when its keys are set, else local."""
    acct, token = os.environ.get("CLOUDFLARE_ACCOUNT_ID"), os.environ.get("CLOUDFLARE_API_TOKEN")
    if acct and token:
        cf = Cloudflare(acct, token)
        return CachedQuery(CloudflareEmbeddings(cf)), CloudflareReranker(cf)
    return dense_embeddings(), QwenReranker()


def qdrant_client() -> QdrantClient:
    # langchain-qdrant pins the client below 1.16; it works with the 1.20 server (tested), so skip the warning
    return QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=60,
                        check_compatibility=False)


def store(client: QdrantClient, name: str, dense: Embeddings) -> QdrantVectorStore:
    """Hybrid search: dense + BM25, merged with RRF in Qdrant."""
    return QdrantVectorStore(client=client, collection_name=name, embedding=dense, sparse_embedding=BM25Sparse(),
                             retrieval_mode=RetrievalMode.HYBRID, vector_name="dense", sparse_vector_name="bm25",
                             content_payload_key="page_content", metadata_payload_key="metadata")

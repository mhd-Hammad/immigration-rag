"""LangChain parts: embeddings (dense + our BM25), Qdrant hybrid stores, reranker."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

from langchain_community.cross_encoders.base import BaseCrossEncoder
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from langchain_qdrant.sparse_embeddings import SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "embedding"))
from sparse import doc_vector, query_vector, tokens  # noqa: E402

EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"
RERANK_TASK = "Given a question about US employment-based immigration, retrieve legal text that helps answer it"


class BM25Sparse(SparseEmbeddings):
    """Our BM25 (embedding/sparse.py) behind LangChain's sparse interface. Qdrant adds IDF."""

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        avg = sum(len(tokens(t)) for t in texts) / max(len(texts), 1)
        return [SparseVector(indices=i, values=v) for i, v in (doc_vector(t, avg) for t in texts)]

    def embed_query(self, text: str) -> SparseVector:
        i, v = query_vector(text)
        return SparseVector(indices=i, values=v)


class CachedQuery(Embeddings):
    """One question is searched several times (laws, cases, sub-clauses); embed it once."""

    def __init__(self, inner: Embeddings):
        self.inner = inner
        self._query = lru_cache(maxsize=64)(inner.embed_query)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._query(text)


class QwenReranker(BaseCrossEncoder):
    """Qwen3-Reranker as a LangChain cross-encoder. Scores are P("yes"), 0-1."""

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

    gpu = torch.cuda.is_available() if device is None else device == "cuda"
    return CachedQuery(HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cuda" if gpu else "cpu",
                      "model_kwargs": {"torch_dtype": torch.float16} if gpu else {}},
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True, "prompt_name": "query"},  # Qwen3 query prompt
    ))


def qdrant_client() -> QdrantClient:
    return QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=60)


def store(client: QdrantClient, name: str, dense: Embeddings) -> QdrantVectorStore:
    """Hybrid (dense + BM25, merged with RRF inside Qdrant) over an existing collection."""
    return QdrantVectorStore(client=client, collection_name=name, embedding=dense, sparse_embedding=BM25Sparse(),
                             retrieval_mode=RetrievalMode.HYBRID, vector_name="dense", sparse_vector_name="bm25",
                             content_payload_key="page_content", metadata_payload_key="metadata")

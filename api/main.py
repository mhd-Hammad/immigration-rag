"""FastAPI backend: POST /ask runs the LangGraph pipeline; GET /health for the host.

Run: uvicorn api.main:app --port 8000   (from the project root)
Env: QDRANT_URL, QDRANT_API_KEY, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION (required);
     CHAT_DB (SQLite path, default data/chat_memory.sqlite), ALLOWED_ORIGINS (comma-separated, for the frontend),
     RATE_LIMIT_PER_MIN (default 10).
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "retrieval"))

REQUIRED_ENV = ["QDRANT_URL", "QDRANT_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"]
THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    thread_id: str | None = Field(default=None, description="Leave empty to start a new conversation")

    @field_validator("question")
    @classmethod
    def strip(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 3:
            raise ValueError("question is too short")
        return v

    @field_validator("thread_id")
    @classmethod
    def check_thread(cls, v: str | None) -> str | None:
        if v is not None and not THREAD_ID.match(v):
            raise ValueError("thread_id must be 8-64 letters, digits, '-' or '_'")
        return v


class AskResponse(BaseModel):
    thread_id: str
    answer: str
    status: str                 # answered | not_covered | out_of_scope | no_citation
    related_laws: list[dict]
    related_cases: list[dict]
    more_cases: list[dict]
    seconds: float


class RateLimiter:
    """Simple per-client limit (in memory; enough for one server)."""

    def __init__(self, per_minute: int):
        self.per_minute, self.hits = per_minute, defaultdict(deque)

    def allow(self, key: str) -> bool:
        now, q = time.monotonic(), self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return False
        q.append(now)
        return True


def build_real_graph():
    """Load models and connect services once at startup."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    from components import QwenReranker, dense_embeddings, qdrant_client, store
    from graph import build_graph, make_llm
    from guard import PiiMasker, make_input_check, make_scope_check
    from nodes import Search

    missing = [k for k in REQUIRED_ENV if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"missing environment variables: {', '.join(missing)}")
    client, dense = qdrant_client(), dense_embeddings()
    search = Search(client, store(client, "laws", dense), store(client, "cases", dense), QwenReranker())
    llm = make_llm()
    db = Path(os.environ.get("CHAT_DB", ROOT / "data/chat_memory.sqlite"))
    db.parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(db, check_same_thread=False))
    return build_graph(search, llm, pii=PiiMasker(), input_check=make_input_check(make_scope_check(llm)),
                       checkpointer=saver)


def status_of(out: dict) -> str:
    if out.get("blocked"):
        return out["blocked"]
    if not out.get("covered", True):
        return "not_covered"
    return "answered" if out.get("tags_used") else "no_citation"


def create_app(graph=None) -> FastAPI:
    """graph: a compiled LangGraph app; built from the real services when not given (tests pass a stand-in)."""
    limiter = RateLimiter(int(os.environ.get("RATE_LIMIT_PER_MIN", "10")))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.graph = graph if graph is not None else await run_in_threadpool(build_real_graph)
        yield

    app = FastAPI(title="Employment-based immigration RAG", version="0.1", lifespan=lifespan)
    origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "ready": getattr(app.state, "graph", None) is not None}

    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest, request: Request) -> AskResponse:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(status_code=429, detail="Too many questions; please wait a minute.")
        thread_id = req.thread_id or uuid.uuid4().hex
        t = time.time()
        try:
            out = await run_in_threadpool(app.state.graph.invoke, {"question": req.question},
                                          {"configurable": {"thread_id": thread_id}})
        except Exception as e:  # do not leak internals or the question into the error
            raise HTTPException(status_code=502, detail="The answer service failed; please try again.") from e
        cards = out.get("cards") or {}
        return AskResponse(thread_id=thread_id, answer=out["answer"], status=status_of(out),
                           related_laws=cards.get("related_laws", []), related_cases=cards.get("related_cases", []),
                           more_cases=cards.get("more_cases", []), seconds=round(time.time() - t, 1))

    return app


app = create_app()  # models load at server startup, not on import

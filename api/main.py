"""FastAPI backend. Run from the project root: uvicorn api.main:app --port 8000"""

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

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "retrieval"))
from graph import status_of  # noqa: E402

# Optional env: DATABASE_URL (Postgres) or CHAT_DB (SQLite), ALLOWED_ORIGINS, RATE_LIMIT_PER_MIN,
# MAX_QUESTION_CHARS, FRONTEND_DIST, LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY + LANGFUSE_BASE_URL (tracing)
REQUIRED_ENV = ["QDRANT_URL", "QDRANT_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
                "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"]
THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
MAX_QUESTION_CHARS = int(os.environ.get("MAX_QUESTION_CHARS", "1000"))


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)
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
    status: str                 # answered | general | not_covered | out_of_scope | no_citation
    related_laws: list[dict]
    related_cases: list[dict]
    more_cases: list[dict]
    seconds: float


class Turn(BaseModel):
    question: str               # as saved: personal details masked
    answer: str
    status: str
    related_laws: list[dict]
    related_cases: list[dict]
    more_cases: list[dict]
    at: str | None = None       # UTC time of the answer


class ChatResponse(BaseModel):
    thread_id: str
    turns: list[Turn]


class RateLimiter:
    """Questions per minute per client, in memory."""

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
    """Load models and connect services once at startup. Returns (graph, pii masker)."""
    from components import models, qdrant_client, store
    from graph import build_graph, make_llm
    from guard import PiiMasker, make_input_check, make_scope_check
    from nodes import Search

    missing = [k for k in REQUIRED_ENV if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"missing environment variables: {', '.join(missing)}")
    client, (dense, reranker) = qdrant_client(), models()  # Cloudflare models
    search = Search(client, store(client, "laws", dense), store(client, "cases", dense), reranker)
    llm = make_llm()
    # PII is masked before the graph, so traces and saved chats never hold the raw question
    graph = build_graph(search, llm, input_check=make_input_check(make_scope_check(llm)), checkpointer=chat_memory())
    return graph, PiiMasker()


def tracing_on() -> bool:
    """Langfuse tracing when its keys are set (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL)."""
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def run_config(thread_id: str, trace: bool) -> dict:
    config = {"configurable": {"thread_id": thread_id}, "run_name": "ask"}
    if trace:
        from langfuse.langchain import CallbackHandler

        config["callbacks"] = [CallbackHandler()]
        config["metadata"] = {"langfuse_session_id": thread_id}  # one Langfuse session per chat
    return config


def chat_memory():
    """Postgres when DATABASE_URL is set, otherwise SQLite."""
    url = os.environ.get("DATABASE_URL")
    if url:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(url, max_size=4, kwargs={"autocommit": True, "prepare_threshold": 0,
                                                       "row_factory": dict_row})
        saver = PostgresSaver(pool)
        saver.setup()  # creates its tables once
        return saver
    from langgraph.checkpoint.sqlite import SqliteSaver

    db = Path(os.environ.get("CHAT_DB", ROOT / "data/chat_memory.sqlite"))
    db.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(db, check_same_thread=False))


def create_app(graph=None, pii=None) -> FastAPI:
    """graph, pii: built from the real services when graph is not given."""
    limiter = RateLimiter(int(os.environ.get("RATE_LIMIT_PER_MIN", "10")))
    trace = tracing_on()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if graph is not None:
            app.state.graph, app.state.pii = graph, pii
        else:
            app.state.graph, app.state.pii = await run_in_threadpool(build_real_graph)
        yield
        if trace:  # send queued traces before exit
            from langfuse import get_client
            get_client().shutdown()

    app = FastAPI(title="Employment-based immigration RAG", version="0.1", lifespan=lifespan)
    origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"])

    api = APIRouter()

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok", "ready": getattr(app.state, "graph", None) is not None}

    @api.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest, request: Request) -> AskResponse:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(status_code=429, detail="Too many questions; please wait a minute.")
        thread_id = req.thread_id or uuid.uuid4().hex
        t = time.time()
        try:
            question = req.question
            if app.state.pii is not None:
                question, _ = await run_in_threadpool(app.state.pii.mask, question)
            out = await run_in_threadpool(app.state.graph.invoke, {"question": question},
                                          run_config(thread_id, trace))
        except Exception as e:  # no internals in the error
            raise HTTPException(status_code=502, detail="The answer service failed; please try again.") from e
        cards = out.get("cards") or {}
        return AskResponse(thread_id=thread_id, answer=out["answer"], status=status_of(out),
                           related_laws=cards.get("related_laws", []), related_cases=cards.get("related_cases", []),
                           more_cases=cards.get("more_cases", []), seconds=round(time.time() - t, 1))

    @api.get("/chats/{thread_id}", response_model=ChatResponse)
    async def chat(thread_id: str) -> ChatResponse:
        """Reload a saved chat. The thread_id is random, so only its holder can read it."""
        if not THREAD_ID.match(thread_id):
            raise HTTPException(status_code=422, detail="bad thread_id")
        try:
            snap = await run_in_threadpool(app.state.graph.get_state, {"configurable": {"thread_id": thread_id}})
        except Exception as e:
            raise HTTPException(status_code=502, detail="Chat history is not available right now.") from e
        history = (snap.values or {}).get("history") or []
        if not history:
            raise HTTPException(status_code=404, detail="Chat not found.")
        turns = []
        for t in history:
            cards = t.get("cards") or {}
            turns.append(Turn(question=t["question"], answer=t["answer"], status=t.get("status", "answered"),
                              related_laws=cards.get("related_laws", []), related_cases=cards.get("related_cases", []),
                              more_cases=cards.get("more_cases", []), at=t.get("at")))
        return ChatResponse(thread_id=thread_id, turns=turns)

    app.include_router(api, prefix="/api")
    app.add_api_route("/health", health)  # for the host's health check
    dist = Path(os.environ.get("FRONTEND_DIST", ROOT / "frontend/dist"))
    if dist.is_dir():  # serve the built React app from the same address
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()  # models load at startup

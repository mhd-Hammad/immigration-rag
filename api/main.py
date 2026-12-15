"""FastAPI backend. Run from the project root: uvicorn api.main:app --port 8000"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "retrieval"))
from graph import status_of, text_of  # noqa: E402

# Optional env: DATABASE_URL (Postgres) or CHAT_DB (SQLite), ALLOWED_ORIGINS, RATE_LIMIT_PER_MIN,
# MAX_QUESTION_CHARS, FRONTEND_DIST, LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY + LANGFUSE_BASE_URL (tracing)
REQUIRED_ENV = ["QDRANT_URL", "QDRANT_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
                "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"]
THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
log = logging.getLogger("uvicorn.error")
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


def response_of(out: dict, thread_id: str, started: float) -> AskResponse:
    cards = out.get("cards") or {}
    return AskResponse(thread_id=thread_id, answer=out["answer"], status=status_of(out),
                       related_laws=cards.get("related_laws", []), related_cases=cards.get("related_cases", []),
                       more_cases=cards.get("more_cases", []), seconds=round(time.time() - started, 1))


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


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
        app.state.graph, app.state.pii, app.state.failed = graph, pii, False
        if graph is None:  # load in the background, so the server answers right away while it starts
            def load() -> None:
                try:
                    g, p = build_real_graph()
                    app.state.pii, app.state.graph = p, g  # graph last: it marks the app ready
                    log.info("ready")
                except Exception:
                    app.state.failed = True
                    log.exception("startup failed")
            threading.Thread(target=load, name="startup", daemon=True).start()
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
    def health() -> JSONResponse:
        """200 while starting (the host sees the server is up), 503 only if startup failed."""
        if getattr(app.state, "graph", None) is not None:
            return JSONResponse({"status": "ok", "ready": True})
        failed = getattr(app.state, "failed", False)
        return JSONResponse({"status": "failed" if failed else "starting", "ready": False},
                            status_code=503 if failed else 200)

    def require_ready() -> None:
        if getattr(app.state, "graph", None) is None:
            raise HTTPException(status_code=503, detail="The assistant is starting up; please try again shortly.",
                                headers={"Retry-After": "5"})

    def admit(request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(status_code=429, detail="Too many questions; please wait a minute.")

    def masked(question: str) -> str:
        return app.state.pii.mask(question)[0] if app.state.pii is not None else question

    @api.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest, request: Request) -> AskResponse:
        require_ready()  # before the rate limit, so waiting for startup doesn't use it up
        admit(request)
        thread_id = req.thread_id or uuid.uuid4().hex
        t = time.time()
        try:
            question = await run_in_threadpool(masked, req.question)
            out = await run_in_threadpool(app.state.graph.invoke, {"question": question},
                                          run_config(thread_id, trace))
        except Exception as e:  # no internals in the error
            raise HTTPException(status_code=502, detail="The answer service failed; please try again.") from e
        return response_of(out, thread_id, t)

    @api.post("/ask/stream")
    async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
        """Server-sent events: step (progress), token (answer words as written), done (checked answer), error."""
        require_ready()
        admit(request)
        thread_id = req.thread_id or uuid.uuid4().hex
        loop, queue = asyncio.get_running_loop(), asyncio.Queue()

        def put(event: str, data: dict | None) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event, data))

        def work() -> None:  # sync graph and checkpointer, so it runs in a thread
            t = time.time()
            try:
                inp, config = {"question": masked(req.question)}, run_config(thread_id, trace)
                out: dict = {}
                for mode, chunk in app.state.graph.stream(inp, config, stream_mode=["updates", "messages", "values"]):
                    if mode == "values":
                        out = chunk  # full state after each step; the last one is the result
                    elif mode == "messages":
                        msg, meta = chunk
                        if meta.get("langgraph_node") == "generate" and (text := text_of(msg)):
                            put("token", {"text": text})
                    else:
                        for node, update in chunk.items():
                            info = {"node": node}
                            for k in ("covered", "needs_general"):
                                if isinstance(update, dict) and k in update:
                                    info[k] = update[k]
                            put("step", info)
                put("done", response_of(out, thread_id, t).model_dump())
            except Exception:  # no internals in the error
                put("error", {"detail": "The answer service failed; please try again."})
            finally:
                put("end", None)

        async def events():
            worker = loop.run_in_executor(None, work)
            yield sse("step", {"node": "start", "thread_id": thread_id})
            while True:
                event, data = await queue.get()
                if event == "end":
                    break
                yield sse(event, data)
            await worker

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @api.get("/chats/{thread_id}", response_model=ChatResponse)
    async def chat(thread_id: str) -> ChatResponse:
        """Reload a saved chat. The thread_id is random, so only its holder can read it."""
        require_ready()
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

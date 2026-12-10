"""Milestone 12: the web app. A chat page plus a small JSON/SSE API around graph.ask / graph.ask_stream.

Guardrails at the web edge (the answer guardrails live in the graph):
- Input: question 1-500 characters; session id must look like a random id.
- Abuse and cost: per-visitor limits (per minute and per day) and a daily cap for the whole site, so a
  public link cannot burn the free Groq quota. In memory, so they reset when the server restarts.
- No API docs pages, no CORS (the page and the API share one origin, so other sites cannot call it
  from a browser), strict security headers, and errors that reveal nothing (details go to the log).
Run locally: uv run uvicorn counterdesk.api:app --reload   then open http://127.0.0.1:8000
"""
import json
import logging
import os
import queue
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from counterdesk import graph

log = logging.getLogger("counterdesk.api")
STATIC = Path(__file__).parent / "static"

MAX_QUESTION_CHARS = 500
PER_MINUTE = int(os.getenv("COUNTERDESK_LIMIT_PER_MINUTE", "6"))
PER_DAY = int(os.getenv("COUNTERDESK_LIMIT_PER_DAY", "40"))
SITE_PER_DAY = int(os.getenv("COUNTERDESK_LIMIT_SITE_PER_DAY", "300"))
GENERIC_ERROR = "Something went wrong. Please ask the senior pharmacist."

SECURITY_HEADERS = {
    "Content-Security-Policy": ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9-]{8,64}$")


class RateLimiter:
    """Sliding windows per visitor, plus one daily counter for the whole site."""

    def __init__(self):
        self.hits: dict[str, deque] = defaultdict(deque)
        self.site_day, self.site_count = time.strftime("%Y-%m-%d"), 0

    def check(self, visitor: str) -> str | None:
        """None if allowed (and counted); otherwise the reason it was refused."""
        now, today = time.time(), time.strftime("%Y-%m-%d")
        if today != self.site_day:
            self.site_day, self.site_count = today, 0
        if self.site_count >= SITE_PER_DAY:
            return "The demo has reached today's question limit. Please try again tomorrow."
        hits = self.hits[visitor]
        while hits and now - hits[0] > 86400:
            hits.popleft()
        if len(hits) >= PER_DAY:
            return "You have reached today's question limit for this demo."
        if sum(1 for t in hits if now - t < 60) >= PER_MINUTE:
            return "Too many questions in a minute. Please wait a moment."
        hits.append(now)
        self.site_count += 1
        return None


limiter = RateLimiter()


def visitor_id(request: Request) -> str:
    # Behind Render's proxy the client address is in X-Forwarded-For. It can be spoofed, so the
    # per-visitor limit is a speed bump; the site-wide daily cap is what protects the quota.
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def allow(request: Request) -> None:
    refused = limiter.check(visitor_id(request))
    if refused:
        raise HTTPException(status_code=429, detail=refused, headers={"Retry-After": "60"})


def public_result(state: dict) -> dict:
    """Only what the page needs; no chunks, prompts or internal errors."""
    return {"status": state["status"], "route": state["route"], "reply": state["reply"]}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:  # load the embedding model and the index before the first visitor (no model calls)
        graph.hybrid_search("warm-up", 1)
    except Exception:  # noqa: BLE001
        log.exception("warm-up failed")
    yield


app = FastAPI(title="CounterDesk", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    return response


@app.exception_handler(Exception)
async def hide_errors(request: Request, exc: Exception):
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"error": GENERIC_ERROR})


@app.get("/")
def page():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}  # no model calls: safe for uptime checks


@app.post("/api/ask")
def ask(body: AskRequest, request: Request):
    allow(request)
    return public_result(graph.ask(body.question.strip(), thread_id=body.session_id))


@app.post("/api/ask/stream")
def ask_stream(body: AskRequest, request: Request):
    """Server-sent events: one "step" event per finished step, then "final" (or "error")."""
    allow(request)

    # The whole turn runs in one worker thread: the tracing context opened inside ask_stream must be
    # closed in the same thread (Starlette would otherwise resume the generator on different threads).
    events_q: queue.Queue = queue.Queue()

    def worker():
        try:
            for event in graph.ask_stream(body.question.strip(), thread_id=body.session_id):
                events_q.put(event)
        except Exception:  # noqa: BLE001
            log.exception("stream failed")
            events_q.put({"type": "error"})
        finally:
            events_q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def events():
        while (event := events_q.get()) is not None:
            if event["type"] == "step":
                yield f"event: step\ndata: {json.dumps({'label': event['label']})}\n\n"
            elif event["type"] == "final":
                yield f"event: final\ndata: {json.dumps(public_result(event['state']))}\n\n"
            else:
                yield f"event: error\ndata: {json.dumps({'error': GENERIC_ERROR})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
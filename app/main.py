"""FastAPI service: GET /health and POST /chat.

Stateless: every /chat call carries the full conversation history; the service
keeps no per-conversation state.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI

from .agent import get_agent
from .retrieval import get_retriever
from .schemas import ChatRequest, ChatResponse

load_dotenv()

app = FastAPI(title="SHL Assessment Recommender", version="1.0.0")


@app.on_event("startup")
def _warmup() -> None:
    # Build embeddings once so the first /chat isn't slow. Retriever load is safe
    # even without an API key (the LLM client is created lazily on first /chat).
    try:
        get_retriever().warmup()
    except Exception:
        pass


@app.get("/")
def root() -> dict:
    """Friendly landing response so the bare URL isn't a bare 404."""
    return {
        "service": "SHL Conversational Assessment Recommender",
        "status": "running",
        "endpoints": {
            "GET /health": "readiness check",
            "POST /chat": "send {\"messages\": [...]}, returns reply + recommendations",
        },
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    return get_agent().respond(req.messages)

# SHL Conversational Assessment Recommender

A stateless conversational agent that takes a hiring manager from a vague intent
("I'm hiring a Java developer") to a grounded shortlist of SHL assessments through
dialogue. Built for the SHL AI Intern take-home.

## What it does

- **Clarifies** vague queries before recommending (never recommends on turn 1 for
  "I need an assessment").
- **Recommends** 1–10 assessments with names + real catalog URLs once it has context.
- **Refines** the shortlist when the user changes constraints mid-conversation.
- **Compares** named assessments using grounded catalog descriptions.
- **Refuses** off-topic requests, general hiring/legal advice, and prompt injection.
- Every URL it returns comes from the provided SHL catalog — nothing is invented.

## Architecture

```
POST /chat (full history)
      │
      ▼
  ┌─────────┐   plan (action + facet queries)   ┌──────────────────┐
  │ PLANNER │ ─────────────────────────────────▶│  clarify/refuse  │──▶ reply, no recs
  │  (LLM)  │                                    └──────────────────┘
  └─────────┘
      │ recommend / refine / compare
      ▼
  ┌──────────────────────┐   BM25 + embeddings (RRF)   ┌──────────┐
  │  HYBRID RETRIEVAL     │ ──────────────────────────▶│ COMPOSER │──▶ reply + shortlist
  │  + pinned staples     │   top-N candidates          │  (LLM)   │    (catalog-only)
  └──────────────────────┘                             └──────────┘
```

- **Hybrid retrieval:** BM25 (lexical) + `fastembed` bge-small dense embeddings,
  fused with Reciprocal Rank Fusion over the 377-item catalog. Brute-force cosine
  (no ANN index needed at this scale). `fastembed` is ONNX-based — deliberately no
  torch, to fit Render's free-tier memory.
- **Portfolio staples:** OPQ32r (personality) and Verify Interactive G+ (cognitive)
  are pinned into the candidate pool, because most professional/graduate shortlists
  bundle them and no role-query retrieves them by keyword. This lifts the retrieval
  ceiling from Recall@10 ≈ 0.48 → ~0.85.
- **Anti-hallucination:** the composer may only return names present in the retrieved
  candidate set; they are mapped back to exact catalog `name`/`url`/`test_type`. Any
  invented name is dropped.
- **Strict schema:** a Pydantic response model is the hard gate; on any LLM/parse
  failure the agent falls back to a safe clarify response, so we never emit invalid
  schema.

## API

`GET /health` → `{"status": "ok"}` (HTTP 200)

`POST /chat`
```json
{ "messages": [ {"role": "user", "content": "Hiring a Java developer"} ] }
```
→
```json
{
  "reply": "...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"}
  ],
  "end_of_conversation": false
}
```
`recommendations` is empty while clarifying/refusing, 1–10 items on a committed
shortlist. Stateless: every call carries the full conversation history.

## Run locally

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Windows
cp .env.example .env                               # add your GROQ_API_KEY
.venv/Scripts/uvicorn app.main:app --reload
```

## Evaluate

```bash
.venv/Scripts/python eval/retrieval_ceiling.py     # retrieval upper bound
.venv/Scripts/python eval/replay.py                # end-to-end Recall@10 on traces
```

## Stack

FastAPI · Groq (Llama 3.3 70B) · fastembed (bge-small) · rank-bm25 · Render.

## Layout

```
app/       main.py (API) · agent.py · retrieval.py · catalog.py · prompts.py · schemas.py
eval/      extract_traces.py · retrieval_ceiling.py · replay.py
data/      shl_product_catalog.json · traces/
```

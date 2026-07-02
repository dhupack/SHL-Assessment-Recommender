# Approach — Conversational SHL Assessment Recommender

## Problem framing
Build a stateless conversational agent that takes a recruiter from a vague intent to
a grounded shortlist of SHL Individual Test Solutions, exposed as `GET /health` and
`POST /chat`. The agent must clarify, recommend (1–10), refine, compare, and refuse
off-topic/injection input — and never return a URL that isn't in the catalog. Scoring
is Recall@10 on final shortlists, plus hard schema gates and behavior probes.

## System design
Two fast LLM calls per turn (Groq `llama-3.1-8b-instant`), with retrieval in between:

```
POST /chat → PLANNER (action + per-facet search queries)
           → clarify / refuse  → reply, no recommendations
           → HYBRID RETRIEVAL (+ pinned staples) → COMPOSER → reply + shortlist
```

- **Planner** classifies the turn (clarify / recommend / refine / compare / refuse) and,
  for catalog actions, emits 2–6 keyword-rich queries — one per distinct skill, tool,
  or competency. Clarify/refuse short-circuit here (one call).
- **Composer** receives only the retrieved candidates and selects the shortlist by
  exact name. It never sees the full catalog, which bounds hallucination.

**Statelessness:** every call re-derives everything from the supplied `messages`; no
server-side conversation state.

## Retrieval
Hybrid over 377 assessments: **BM25** (lexical) + **bge-small dense embeddings**
(`fastembed`, ONNX — no torch, to fit a 512 MB free tier), fused with **Reciprocal
Rank Fusion**. At this scale a brute-force cosine beats a dedicated ANN index on
simplicity, so we skip FAISS/Chroma. Queries are run per-facet and unioned, which
recovers role-specific tests that a single concatenated query crowds out.

**Key insight — the portfolio pattern.** SHL shortlists bundle role-specific skill
tests **+ a cognitive test (Verify Interactive G+) + a personality test (OPQ32r)**.
OPQ32r appears in 7/10 sample traces but has zero lexical overlap with a role query
like "MS Excel", so retrieval never surfaces it. We **pin these two staples** into the
candidate pool and force them into professional/graduate shortlists (unless explicitly
declined). This alone lifted the retrieval ceiling from Recall@10 ≈ 0.48 → ~0.85.

## Prompt design
- The composer prompt pushes a **generous, thorough** shortlist: one item per named
  skill, plus the cognitive/personality components, aiming for 4–8 (max 10) — because
  Recall@K rewards coverage and never penalizes extra valid items.
- The planner is biased **strongly toward recommending**: given the 8-turn cap, it
  clarifies at most once and commits as soon as any concrete role/skill appears.
- Grounding is enforced structurally, not just by instruction: the composer may only
  return names present in the candidate list, which are mapped back to catalog
  `name`/`url`/`test_type`. Invented names are dropped.

## Robustness / hard gates
- **Strict Pydantic response model** is the contract; any LLM/JSON failure falls back
  to a safe clarify response, so we never emit invalid schema.
- **Staple safety-net** respects explicit edits: a staple is suppressed only when a
  negation sits adjacent to its keyword ("remove the personality test"), so the
  simulated user's frequent "no preference" does not trip it. Staples take priority and
  trim tail items to stay ≤10.
- **Retry with backoff** on 429/5xx keeps the deployed service alive under the
  evaluator's request rate.

## Evaluation
- **Scripted replay** (`eval/replay.py`) plays each trace's user turns against the
  stateless agent and computes Recall@10 on the final shortlist — a fast, deterministic
  proxy (pessimistic, since it doesn't answer the agent's own questions).
- **Retrieval-ceiling probe** (`eval/retrieval_ceiling.py`) isolates retrieval quality
  from agent behavior, telling us where the headroom actually is.
- **Behavior probes** (`eval/probes.py`) assert the pass/fail gates: no rec on vague
  turn-1, refuse off-topic/legal/injection, no hallucinated URLs, honored edits.

**Measured progress (mean Recall@10):** 0.285 → 0.549 (staples + fuller shortlists) →
0.609 (less over-clarifying) → **0.654** (staple-priority trimming + deterministic
composer). Behavior probes: **7/7**. Retrieval ceiling ≈ 0.85.

## What didn't work / trade-offs
- **`llama-3.3-70b-versatile`** gave slightly better prose but its free-tier 100K
  tokens/day cap is exhausted by a couple of eval runs and would fail the evaluator's
  multi-conversation replay. Switched to **8B-instant** (higher daily budget, faster,
  same structured-selection quality here).
- **Chasing the last public-trace misses** (OPQ companion *reports*, a Rust→Linux
  semantic leap, DSI) meant tuning to 10 examples with a holdout set present — high
  overfitting risk for little generalizable gain, so we stopped.
- A single combined call per turn was simpler but lost the multi-query recall gain
  (0.63 → 0.85 ceiling), so we kept the plan→retrieve→compose split.

## Stack & AI-tool usage
FastAPI · Groq (Llama 3.1 8B) · fastembed (bge-small) · rank-bm25 · Render.
AI coding assistant (Claude) was used for scaffolding, the eval harness, and prompt
iteration; all design decisions, the retrieval strategy, and the evaluation were
author-driven and are defensible line by line.

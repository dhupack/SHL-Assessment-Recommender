# Approach — Conversational SHL Assessment Recommender

## Problem framing
Build a stateless conversational agent that takes a recruiter from a vague intent to a
grounded shortlist of SHL Individual Test Solutions, exposed as `GET /health` and
`POST /chat`. It must clarify, recommend (1–10), refine, compare, and refuse
off-topic/injection input — and never return a URL outside the catalog. Scoring is
Recall@10 on final shortlists, plus hard schema gates and behavior probes.

## System design
Per turn we make two fast LLM calls (Groq `llama-3.1-8b-instant`, used only for
reasoning/dialogue) with keyword retrieval (BM25) in between — no embedding model:

```
POST /chat
   -> PLANNER  (LLM: pick action + per-facet search queries)
        -> clarify / refuse / compare  -> reply only (compare = grounded answer, no shortlist)
        -> RETRIEVAL (BM25 keyword search + pinned staples)
             -> COMPOSER (LLM: write reply + select shortlist from candidates)
```

- **Planner** classifies the turn (clarify / recommend / refine / compare / refuse) and,
  for shortlist turns, emits 2–6 keyword-rich facet queries — one per skill/tool/
  competency. Clarify/refuse/compare short-circuit without committing a shortlist.
- **Composer** sees only the retrieved candidates and selects the shortlist by exact
  name. It never sees the full catalog, which structurally bounds hallucination.
- **Stateless:** every call rebuilds everything from the supplied `messages`; no
  server-side state. The composer therefore re-emits the *complete* shortlist each turn.

## Retrieval — and why it's lexical, not semantic
I started with hybrid BM25 + dense embeddings (bge-small via fastembed) fused with RRF,
then **measured both against the sample traces**. BM25 *alone* gave a higher candidate
pool ceiling (**Recall@10 0.862 vs 0.812 hybrid**): SHL assessment names are intensely
keyword-driven (Java, SQL, Docker, OPQ, MS Excel...), so lexical matching excels and the
dense signal only diluted the ranking. Dropping embeddings also removed onnxruntime,
which OOM'd the 512 MB instance (below). Net: **higher recall, ~40 MB RSS, faster, simpler.**
Retrieval is fed both the user's literal messages (BM25 rewards exact terms) and the
planner's per-facet queries; per-facet unioning recovers role-specific tests a single
concatenated query would crowd out.

**Key domain insight — the portfolio pattern.** SHL shortlists bundle role-specific
skill tests **+ a cognitive test (Verify Interactive G+) + a personality test (OPQ32r)**.
OPQ32r appears in 7/10 traces but has zero lexical overlap with a role query like
"MS Excel", so it is never retrieved by content. I **pin these two staples** into the
candidate pool and force them into professional/graduate shortlists unless the user
explicitly declines — this alone lifted the pool ceiling from ~0.48 to ~0.86. A per-facet
"coverage net" (guarantee the top BM25 hit for each skill query) anchors selection when
the 8B composer omits an obvious match.

## Prompt design & grounding
- The composer is pushed toward **generous, thorough** shortlists (one item per named
  skill + cognitive/personality components, 4–8, max 10) — Recall@K rewards coverage and
  never penalizes extra valid items.
- The planner is biased **strongly toward recommending** (given the 8-turn cap it
  clarifies at most once) and now recognizes compare phrasings ("difference between X and
  Y", "X vs Y") as questions, not shortlist requests.
- Grounding is enforced **structurally, not by instruction**: the composer may only
  return names present in the candidate list, mapped back to catalog `name`/`url`/
  `test_type`; invented names are dropped. `test_type` is derived from the catalog's
  primary category (the evaluator grades on name/URL membership).

## Robustness / hard gates
- **Strict Pydantic response model** is the contract; any LLM/JSON failure falls back to
  a safe clarify response, so we never emit invalid schema.
- **Staple safety-net** respects edits: a staple is suppressed only when a negation sits
  adjacent to its keyword ("remove the personality test"), so the simulated user's
  frequent "no preference" does not trip it; staples take priority and trim tail items to
  stay ≤10.
- **Retry with backoff** on 429/5xx keeps the service alive under the evaluator's rate.

## Evaluation
- **Scripted replay** (`eval/replay.py`) plays each trace's user turns against the agent
  and computes Recall@10 on the final shortlist — a fast, deterministic (pessimistic)
  proxy for the LLM-simulated-user harness. It sleeps ~20 s between traces because Groq's
  free-tier tokens-per-minute limit would otherwise randomly zero out some traces and
  corrupt the mean (a real measurement pitfall I hit).
- **Retrieval-ceiling probe** isolates retrieval quality from agent behavior.
- **Behavior probes** (`eval/probes.py`) assert the pass/fail gates: no rec on vague
  turn-1, refuse off-topic/legal/injection, no hallucinated URLs, honored edits.

**Results:** clean mean **Recall@10 = 0.631** (pool ceiling ≈ 0.86); **behavior probes
7/7**; steady-state RSS ≈ 40 MB.

## What didn't work / trade-offs
- **`llama-3.3-70b-versatile`** read marginally better but its free-tier 100K-tokens/day
  cap is exhausted by two eval runs and would fail the evaluator's multi-conversation
  replay. Switched to **8B-instant** (higher budget, faster, same structured-selection
  quality here).
- **Dense embeddings** looked right on paper but the app idle-loaded at **2.6 GB** —
  fastembed silently forks one worker per CPU core, each loading its own onnxruntime.
  Measuring RSS before deploy caught it; `parallel=1` cut it to ~300 MB, and the ceiling
  comparison then showed dense wasn't earning its keep, so I removed it entirely (down to ~40 MB).
- **Coverage-priority ordering** (facet hits before composer picks) fixed one trace but
  regressed three — a clear overfitting signal on 10 examples with a holdout present, so I
  reverted it.
- **Compare** initially over-returned a full shortlist; corrected to a grounded answer
  with empty recommendations, matching the schema's "shortlist = commitment" rule.

## Stack & AI-tool usage
FastAPI · Groq (Llama 3.1 8B) · rank-bm25 · Render. An AI coding assistant (Claude) was
used for scaffolding, the eval harness, and prompt iteration; the retrieval strategy,
design decisions, and every measurement above were author-driven and are defensible
line by line.

"""Scripted replay evaluation over the sample traces.

For each trace we replay the labeled user turns in order against our stateless
agent, growing the conversation history each turn. We then compute Recall@10 on
the final committed shortlist. This is a fast, deterministic proxy for the real
LLM-simulated-user harness — good for iterating on retrieval/prompts.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

from app.agent import get_agent
from app.schemas import Message
from eval.extract_traces import load_traces


def recall_at_k(got_urls: list[str], expected_urls: list[str], k: int = 10) -> float:
    if not expected_urls:
        return 1.0
    top = set(got_urls[:k])
    return len(top & set(expected_urls)) / len(set(expected_urls))


def run() -> None:
    agent = get_agent()
    agent.retriever.warmup()
    traces = load_traces()

    import time
    recalls = []
    for ti, t in enumerate(traces):
        if ti:
            time.sleep(20)  # stay under Groq free-tier tokens-per-minute during batch
        history: list[Message] = []
        final_recs: list[str] = []
        for i, um in enumerate(t["user_messages"]):
            history.append(Message(role="user", content=um))
            resp = agent.respond(history)
            history.append(Message(role="assistant", content=resp.reply))
            if resp.recommendations:
                final_recs = [r.url for r in resp.recommendations]
        r = recall_at_k(final_recs, t["expected_urls"])
        recalls.append(r)
        missed = [e["name"] for e in t["expected"]
                  if e["url"] not in set(final_recs[:10])]
        print(f"{t['id']}: recall@10={r:.2f}  n_recs={len(final_recs)}  "
              f"missed={missed}")

    print(f"\nMean Recall@10 = {sum(recalls)/len(recalls):.3f}")


if __name__ == "__main__":
    run()

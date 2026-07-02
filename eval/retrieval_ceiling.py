"""Measure the retrieval ceiling: with a perfect agent that recommends exactly the
retrieved candidates, what Recall@K could we reach on the sample traces?

For each trace we build a query from all user messages (the info the agent would
eventually have) and check how many expected assessments appear in top-K.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.retrieval import get_retriever
from eval.extract_traces import load_traces


def main(ks=(10, 15, 25, 40)) -> None:
    r = get_retriever()
    r.warmup()
    traces = load_traces()
    for k in ks:
        recalls = []
        for t in traces:
            query = " ".join(t["user_messages"])
            hits = r.search(query, top_k=k)
            got = {a.url for a, _ in hits}
            exp = set(t["expected_urls"])
            recall = len(got & exp) / len(exp) if exp else 1.0
            recalls.append(recall)
        mean = sum(recalls) / len(recalls)
        print(f"K={k:>3}  mean recall = {mean:.3f}")

    # Per-trace detail at K=25
    print("\nPer-trace misses at K=25:")
    for t in traces:
        query = " ".join(t["user_messages"])
        hits = r.search(query, top_k=25)
        got = {a.url for a, _ in hits}
        missed = [e["name"] for e in t["expected"] if e["url"] not in got]
        flag = "OK" if not missed else f"MISS {missed}"
        print(f"  {t['id']}: {flag}")


if __name__ == "__main__":
    main()

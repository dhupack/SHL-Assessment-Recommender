"""Parse the provided sample conversation traces into structured cases.

Each trace (C1..C10) is a multi-turn markdown conversation. The final agent table
holds the labeled expected shortlist (name + URL). We also collect all user
messages to use as a retrieval query / simulated-user fact source.
"""
from __future__ import annotations

import glob
import os
import re

TRACE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data", "traces", "GenAI_SampleConversations",
)

_URL_RE = re.compile(r"https://www\.shl\.com/products/product-catalog/view/[^>\s|)]+")
_TABLE_ROW_RE = re.compile(
    r"\|\s*\d+\s*\|\s*(?P<name>.+?)\s*\|\s*(?P<type>[A-Z])\s*\|.*?"
    r"(?P<url>https://www\.shl\.com/products/product-catalog/view/[^>\s|)]+)"
)


def _norm_url(u: str) -> str:
    return u.rstrip("/") + "/"


def parse_trace(path: str) -> dict:
    text = open(path, encoding="utf-8").read()
    # User messages appear as blockquotes after a **User** marker.
    user_msgs = []
    blocks = re.split(r"\*\*User\*\*", text)
    for b in blocks[1:]:
        # take the blockquote lines up to the next bold marker
        seg = b.split("**Agent**")[0]
        quoted = " ".join(
            line.strip()[1:].strip()
            for line in seg.splitlines()
            if line.strip().startswith(">")
        ).strip()
        if quoted:
            user_msgs.append(quoted)

    # Expected shortlist = the LAST table in the trace (final committed shortlist).
    tables: list[list[dict]] = []
    current: list[dict] = []
    prev_was_row = False
    for line in text.splitlines():
        m = _TABLE_ROW_RE.search(line)
        if m:
            current.append({
                "name": m.group("name").strip(),
                "test_type": m.group("type"),
                "url": _norm_url(m.group("url")),
            })
            prev_was_row = True
        else:
            if prev_was_row and current:
                tables.append(current)
                current = []
            prev_was_row = False
    if current:
        tables.append(current)

    expected = tables[-1] if tables else []
    return {
        "id": os.path.splitext(os.path.basename(path))[0],
        "user_messages": user_msgs,
        "expected": expected,
        "expected_urls": [e["url"] for e in expected],
    }


def load_traces() -> list[dict]:
    out = [parse_trace(p) for p in sorted(glob.glob(os.path.join(TRACE_DIR, "*.md")))]
    return sorted(out, key=lambda t: (len(t["id"]), t["id"]))


if __name__ == "__main__":
    for t in load_traces():
        print(f"{t['id']}: {len(t['user_messages'])} user msgs, "
              f"{len(t['expected'])} expected -> "
              f"{[e['name'] for e in t['expected']]}")

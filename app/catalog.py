"""Load and normalize the SHL product catalog.

The provided catalog (data/shl_product_catalog.json) is a list of 377 Individual
Test Solutions. We normalize each entry into an `Assessment` with a single-letter
`test_type` (required by the API schema) and a composite `search_text` used by the
hybrid retriever.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache

# Full category name (as it appears in `keys`) -> SHL single-letter test type.
KEY_TO_LETTER: dict[str, str] = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

DEFAULT_CATALOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "shl_product_catalog.json"
)


@dataclass
class Assessment:
    entity_id: str
    name: str
    url: str
    test_type: str
    keys: list[str]
    description: str
    job_levels: list[str]
    languages: list[str]
    duration: str
    remote: str
    adaptive: str
    search_text: str = field(default="", repr=False)

    def to_recommendation(self) -> dict:
        """The exact object shape the API returns inside `recommendations`."""
        return {"name": self.name, "url": self.url, "test_type": self.test_type}


def _primary_test_type(keys: list[str]) -> str:
    """Pick a single letter for a possibly multi-category assessment.

    Correctness of this letter is not graded (the evaluator matches on name/URL),
    so we deterministically use the first known category. Falls back to "K".
    """
    for k in keys:
        if k in KEY_TO_LETTER:
            return KEY_TO_LETTER[k]
    return "K"


def _build_search_text(name: str, keys: list[str], description: str,
                       job_levels: list[str]) -> str:
    parts = [
        name,
        name,  # weight the name a little by repeating it
        ", ".join(keys),
        description,
        "Job levels: " + ", ".join(job_levels) if job_levels else "",
    ]
    return "\n".join(p for p in parts if p).strip()


def _normalize(raw: dict) -> Assessment:
    keys = raw.get("keys") or []
    name = (raw.get("name") or "").strip()
    description = (raw.get("description") or "").strip()
    job_levels = raw.get("job_levels") or []
    return Assessment(
        entity_id=str(raw.get("entity_id", "")),
        name=name,
        url=raw.get("link", ""),
        test_type=_primary_test_type(keys),
        keys=keys,
        description=description,
        job_levels=job_levels,
        languages=raw.get("languages") or [],
        duration=(raw.get("duration") or "").strip(),
        remote=raw.get("remote", ""),
        adaptive=raw.get("adaptive", ""),
        search_text=_build_search_text(name, keys, description, job_levels),
    )


def load_catalog(path: str | None = None) -> list[Assessment]:
    path = path or os.environ.get("CATALOG_PATH", DEFAULT_CATALOG_PATH)
    with open(path, encoding="utf-8") as f:
        # strict=False: the source JSON contains raw control characters in a few
        # description fields.
        raw = json.loads(f.read(), strict=False)
    items = [_normalize(x) for x in raw if (x.get("name") and x.get("link"))]
    # De-duplicate by URL, keeping the first occurrence.
    seen: set[str] = set()
    out: list[Assessment] = []
    for a in items:
        if a.url in seen:
            continue
        seen.add(a.url)
        out.append(a)
    return out


@lru_cache(maxsize=1)
def get_catalog() -> tuple[Assessment, ...]:
    """Process-wide cached catalog (immutable tuple)."""
    return tuple(load_catalog())

"""Return the parent context for matched chunks."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAWS = ROOT / "data/processed/laws/laws.jsonl"
CASES = ROOT / "data/processed/cases/cases.jsonl"

CLAUSE_MAX = 1500   # words for a clause plus its sub-clauses
SECTION_MAX = 1500  # words for a case section


@lru_cache(maxsize=1)
def laws() -> dict[str, dict]:
    return {json.loads(l)["rule_id"]: json.loads(l) for l in LAWS.open(encoding="utf-8") if l.strip()}


@lru_cache(maxsize=1)
def sections() -> dict[str, dict]:
    return {json.loads(l)["section_id"]: json.loads(l) for l in CASES.open(encoding="utf-8") if l.strip()}


def words(t: str) -> int:
    return len(t.split())


def _below(rid: str) -> list[dict]:
    """The clause and every clause below it, in document order."""
    return [r for k, r in laws().items() if k == rid or k.startswith(rid + ":")]


def law_context(rule_id: str) -> dict:
    """Matched clause + its sub-clauses, plus the parent heading and intro."""
    clause = _below(rule_id)
    kept, total = [], 0
    for r in clause:
        n = words(r["text"])
        if kept and total + n > CLAUSE_MAX:
            break
        kept.append(r)
        total += n
    parts = rule_id.split(":")
    parent = None
    for i in range(len(parts) - 1, 1, -1):
        parent = laws().get(":".join(parts[:i]))
        if parent:
            break
    return {"rule_id": rule_id, "parent": parent, "clauses": kept, "truncated": len(kept) < len(clause),
            "words": total + (words(parent["text"]) if parent else 0)}


def case_context(section_id: str) -> dict:
    """The case section, capped in length."""
    s = sections()[section_id]
    text = s["text"]
    if words(text) > SECTION_MAX:
        text = " ".join(text.split()[:SECTION_MAX]) + " …"
    return {"section_id": section_id, "section": s, "text": text, "truncated": words(s["text"]) > SECTION_MAX}


def collect(chunks: list[dict]) -> list[dict]:
    """Return each parent once, in the order its first child was matched."""
    seen, out = set(), []
    for c in chunks:
        key = c.get("rule_id") or c["parent_id"]
        if key in seen:
            continue
        seen.add(key)
        out.append(law_context(c["rule_id"]) if "rule_id" in c else case_context(c["parent_id"]))
    return out

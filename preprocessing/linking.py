"""Match a cited rule_id to law records."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAWS = ROOT / "data/processed/laws/laws.jsonl"


@dataclass
class Resolution:
    target: str | None   # rule_id (record or branch prefix) the citation attaches to
    match: str           # exact | deeper | branch | part | none


class LawIndex:
    def __init__(self, rule_ids: list[str]):
        self.by_lower = {r.lower(): r for r in rule_ids}
        self.branches: dict[str, str] = {}   # lowercase prefix -> original-case prefix
        self.parts: dict[str, str] = {}      # "cfr:8:103" -> "cfr:8:103"
        for rid in rule_ids:
            p = rid.split(":")
            for i in range(2, len(p)):
                pref = ":".join(p[:i])
                self.branches.setdefault(pref.lower(), pref)
            if p[0] == "cfr" and len(p) >= 3 and "." in p[2]:
                part = ":".join(p[:2] + [p[2].split(".")[0]])
                self.parts.setdefault(part.lower(), part)

    @classmethod
    @lru_cache(maxsize=1)
    def load(cls) -> "LawIndex":
        ids = [json.loads(l)["rule_id"] for l in LAWS.read_text(encoding="utf-8").splitlines() if l.strip()]
        return cls(ids)

    def resolve(self, rid: str) -> Resolution:
        low = rid.lower()
        if low in self.by_lower:
            return Resolution(self.by_lower[low], "exact")
        # Cited provision is itself a branch (e.g. 204.5(j)(3))
        if low in self.branches:
            return Resolution(self.branches[low], "branch")
        p = low.split(":")
        min_len = 3 if p[0] in ("cfr", "pm") else 2   # never fall back past the section
        if p[0] == "pm":
            min_len = 4                                 # pm:vol:part:chapter
        for i in range(len(p) - 1, min_len - 1, -1):
            anc = ":".join(p[:i])
            if anc in self.by_lower:
                return Resolution(self.by_lower[anc], "deeper")
            if anc in self.branches:
                return Resolution(self.branches[anc], "branch")
        if low in self.parts:
            return Resolution(self.parts[low], "part")
        return Resolution(None, "none")

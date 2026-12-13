"""Search steps used as graph nodes: laws -> parents -> cases -> coverage -> prompt sources."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, TypedDict

from qdrant_client import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
from citations import LEVELS, find_citations  # noqa: E402
from terms import categories  # noqa: E402

TOP_LAWS, TOP_CASES = 3, 4
LAW_POOL = int(os.environ.get("LAW_POOL", 30))    # law candidates for the reranker (lower on CPU)
CASE_POOL = int(os.environ.get("CASE_POOL", 20))  # case candidates per law, and for the direct search
MAX_PER_DECISION = 2
# Reranker-scale numbers, tuned for Qwen3-Reranker; a reranker can carry its own (see components.py)
PRECEDENT_EDGE = 0.05  # binding decisions win close scores
MIN_SCORE = 0.9        # below this best score: not covered
RESTATING = {"LAW", "LEGAL FRAMEWORK", "LEGAL STANDARD", "LEGAL STANDARDS", "STATUTORY FRAMEWORK", "INTRODUCTION"}
RESTATING_PENALTY = 0.05  # sections that mostly repeat the law
MORE_RELATED = 5
UNIT_WORDS = 500       # clause + sub-clauses up to this size is sent whole
CARD_WORDS = 30        # words of a law shown on its card
BINDING = {"regulation", "statute"}
BINDING_POOL = 15

WEIGHT = {"precedent": "Binding precedent", "adopted": "Binding on USCIS (adopted decision)",
          "non-precedent": "Not binding (AAO non-precedent)", "district": "Federal district court",
          "circuit": "Federal court of appeals", "supreme": "U.S. Supreme Court"}


class State(TypedDict, total=False):
    question: str
    categories: list[str]
    cited: list[str]          # law rule_ids named in the question
    laws: list[dict]
    cases: list[dict]
    more_cases: list[dict]
    covered: bool
    best_score: float
    sources: str              # text block for the prompt
    cards: dict               # related laws / cases for the UI


def path(rid: str) -> list[str]:
    """rule_id and every level above it."""
    p = rid.split(":")
    base = 3 if p[0] == "cfr" else 2
    return [":".join(p[:i]) for i in range(min(base, len(p)), len(p) + 1)]


def id_label(rid: str) -> str:
    """cfr:8:214.2:h:2:i:B -> 8 CFR 214.2(h)(2)(i)(B); ina:203:b -> INA 203(b)."""
    p = rid.split(":")
    if p[0] == "cfr" and len(p) >= 3:
        return f"{p[1]} CFR {p[2]}" + "".join(f"({x})" for x in p[3:])
    if p[0] == "ina" and len(p) >= 2:
        return f"INA {p[1]}" + "".join(f"({x})" for x in p[2:])
    return rid


ROMAN_VAL = {"i": 1, "v": 5, "x": 10, "l": 50}
BASE = {"cfr": 3, "ina": 2, "pm": 4}  # parts before the first paragraph level


def roman(x: str) -> int:
    v = [ROMAN_VAL.get(c, 0) for c in x.lower()]
    return sum(-a if i + 1 < len(v) and a < v[i + 1] else a for i, a in enumerate(v))


def order_key(rid: str) -> list[int]:
    """Sort key in document order: (h)(2) < (h)(10), (iv) < (v)."""
    p = rid.split(":")
    levels = LEVELS.get(p[0], [])
    key = []
    for i, x in enumerate(p[BASE.get(p[0], 2):]):
        kind = levels[i] if i < len(levels) else ""
        if x.isdigit():
            key.append(int(x))
        elif kind.lower() == "roman":
            key.append(roman(x))
        else:  # letters: a..z, then aa
            key.append((ord(x[0].lower()) - 96) + 26 * (len(x) - 1))
    return key


def plain(text: str) -> str:
    """Text for display: no markdown emphasis marks."""
    return re.sub(r"[*_]", "", text or "").strip()


def body(text: str) -> str:
    """Chunk text without its header line."""
    return text.split("\n\n", 1)[-1]


def any_of(key: str, values: list[str]) -> models.FieldCondition:
    return models.FieldCondition(key=f"metadata.{key}", match=models.MatchAny(any=values))


def one_of(key: str, value: Any) -> models.FieldCondition:
    return models.FieldCondition(key=f"metadata.{key}", match=models.MatchValue(value=value))


class Search:
    """Holds the LangChain parts; its methods are the nodes."""

    def __init__(self, client, laws_store, cases_store, reranker):
        self.client, self.laws_store, self.cases_store, self.reranker = client, laws_store, cases_store, reranker
        self.min_score = getattr(reranker, "min_score", MIN_SCORE)
        self.precedent_edge = getattr(reranker, "precedent_edge", PRECEDENT_EDGE)
        self.restating_penalty = getattr(reranker, "restating_penalty", RESTATING_PENALTY)

    # --- helpers ---
    def scroll(self, name: str, must: list, limit: int = 256) -> list[dict]:
        pts, _ = self.client.scroll(name, scroll_filter=models.Filter(must=must), limit=limit, with_payload=True)
        return [{"text": p.payload["page_content"], **p.payload["metadata"]} for p in pts]

    def hybrid(self, store, q: str, k: int, flt: models.Filter | None) -> list[dict]:
        return [{"text": d.page_content, **d.metadata} for d, _ in store.similarity_search_with_score(q, k=k, filter=flt)]

    def rerank(self, q: str, items: list[dict]) -> list[dict]:
        for it, s in zip(items, self.reranker.score([(q, it["text"]) for it in items])):
            it["score"] = s
        return sorted(items, key=lambda x: -x["score"])

    # --- nodes ---
    def read_citations(self, state: State) -> State:
        q = state["question"]
        cited = []
        for c in find_citations(q):
            if not c.rule_id or c.kind in ("prec", "adopted"):
                continue
            levels = path(c.rule_id)  # deepest level that exists in our laws
            found = {r["rule_id"] for r in self.scroll("laws", [any_of("rule_id", levels)])}
            hit = next((x for x in reversed(levels) if x in found), None)
            if hit and hit not in cited:
                cited.append(hit)
        return {"cited": cited, "categories": categories(q)}

    def search_laws(self, state: State) -> State:
        q, cited = state["question"], state.get("cited", [])
        laws = []
        for rid in cited[:TOP_LAWS]:  # named clauses first; best-matching piece if split
            pieces = self.rerank(q, self.scroll("laws", [one_of("rule_id", rid)]))
            if pieces:
                laws.append(dict(pieces[0], cited=True))
        self.pick(laws, self.rerank(q, self.hybrid(self.laws_store, q, LAW_POOL, None)))
        if laws and not any(l["authority"] in BINDING for l in laws):
            # only Policy Manual found: add the best regulation or statute
            best = self.rerank(q, self.hybrid(self.laws_store, q, BINDING_POOL,
                                              models.Filter(must=[any_of("authority", list(BINDING))])))
            if len(laws) >= TOP_LAWS:
                laws.pop()
            self.pick(laws, best, limit=len(laws) + 1)
        return {"laws": laws}

    @staticmethod
    def pick(laws: list[dict], ranked: list[dict], limit: int = TOP_LAWS) -> None:
        """Add ranked laws up to limit, one per clause family."""
        for it in ranked:
            if len(laws) >= limit:
                break
            if any(a == it["rule_id"] or it["rule_id"].startswith(a + ":") or a.startswith(it["rule_id"] + ":")
                   for a in (l["rule_id"] for l in laws)):
                continue
            laws.append(dict(it, cited=False))

    def below(self, rid: str) -> list[dict]:
        """All sub-clause chunks under rid, in document order."""
        kids = [r for r in self.scroll("laws", [any_of("path", [rid])], limit=400) if r["rule_id"] != rid]
        return sorted(kids, key=lambda r: (order_key(r["rule_id"]), r["piece"]))

    def add_parents(self, state: State) -> State:
        q = state["question"]
        laws = state["laws"]
        for law in laws:
            above = path(law["rule_id"])[:-1]
            recs = {r["rule_id"]: r for r in self.scroll("laws", [any_of("rule_id", above)]) if r["piece"] == 0}
            law["parents"] = [recs[a] for a in reversed(above) if a in recs][:2]   # nearest first

        # siblings like (A)(2) and (A)(3): send their small parent once, whole
        merged, groups = [], {}
        for law in laws:
            if law["parents"]:
                groups.setdefault(law["parents"][0]["rule_id"], []).append(law)
        for pid, group in groups.items():
            if len(group) < 2:
                continue
            p = group[0]["parents"][0]
            kids = self.below(pid)
            if sum(k["words"] for k in kids) + p["words"] <= UNIT_WORDS:
                unit = dict(p, score=max(l["score"] for l in group), cited=any(l["cited"] for l in group),
                            parents=group[0]["parents"][1:], subclauses=kids)
                merged.append((group, unit))
        for group, unit in merged:
            i = laws.index(group[0])
            laws[i] = unit
            for l in group[1:]:
                laws.remove(l)

        for law in laws:
            if "subclauses" in law:
                continue
            kids = self.below(law["rule_id"])
            if kids and sum(k["words"] for k in kids) + law["words"] <= UNIT_WORDS:
                law["subclauses"] = kids  # small: whole clause
            elif kids and not law["parents"]:  # large, no parent: 2 best sub-clauses
                hits = self.hybrid(self.laws_store, q, 2, models.Filter(must=[one_of("parent_id", law["rule_id"])]))
                law["subclauses"] = [k for k in hits if k["rule_id"] != law["rule_id"]][:2]
            else:
                law["subclauses"] = []
        return {"laws": laws}

    def search_cases(self, state: State) -> State:
        q, laws = state["question"], state["laws"]
        pool: dict[str, dict] = {}

        def add(items: list[dict], via: str | None):
            for it in items:
                e = pool.setdefault(it["chunk_id"], dict(it, via=set()))
                if via:
                    e["via"].add(via)

        for law in laws:
            rid = law["rule_id"]
            hits = self.hybrid(self.cases_store, q, CASE_POOL, models.Filter(must=[any_of("cite_paths", [rid])]))
            for p in law["parents"]:  # too few: widen to parents
                if len(hits) >= CASE_POOL:
                    break
                hits += self.hybrid(self.cases_store, q, CASE_POOL - len(hits),
                                    models.Filter(must=[any_of("cite_targets", [p["rule_id"]])]))
            add(hits, rid)
        add(self.hybrid(self.cases_store, q, CASE_POOL, None), None)

        ranked = self.rerank(q, list(pool.values()))
        key = lambda c: (c["score"] + (self.precedent_edge if c["authority"] in ("precedent", "adopted") else 0)
                         - (self.restating_penalty if c["section"] in RESTATING else 0))
        ranked.sort(key=lambda c: -key(c))

        chosen, per_doc, sections = [], {}, set()

        def take(c: dict) -> bool:
            if c["parent_id"] in sections or per_doc.get(c["case_id"], 0) >= MAX_PER_DECISION:
                return False
            chosen.append(c)
            sections.add(c["parent_id"])
            per_doc[c["case_id"]] = per_doc.get(c["case_id"], 0) + 1
            return True

        for law in laws:  # one case per law first
            for c in ranked:
                if law["rule_id"] in c["via"] and c not in chosen and take(c):
                    break
        for c in ranked:
            if len(chosen) >= TOP_CASES:
                break
            if c not in chosen:
                take(c)
        chosen = sorted(chosen[:TOP_CASES], key=lambda c: -key(c))

        law_ids = [l["rule_id"] for l in laws]
        for c in chosen:
            c["applies_to"] = [r for r in law_ids if r in c.get("cite_paths", [])]
            concl = sorted(self.scroll("cases", [one_of("case_id", c["case_id"]), one_of("section", "CONCLUSION")]),
                           key=lambda x: x["piece"])
            c["conclusion"] = " ".join(body(x["text"]) for x in concl) if c["section"] != "CONCLUSION" else ""
        seen = {c["case_id"] for c in chosen}
        more = []
        for c in ranked:
            if len(more) >= MORE_RELATED:
                break
            if c["case_id"] not in seen:
                seen.add(c["case_id"])
                more.append(c)
        return {"cases": chosen, "more_cases": more}

    def coverage_check(self, state: State) -> State:
        best = max([x.get("score", 0.0) for x in state.get("laws", []) + state.get("cases", [])] or [0.0])
        return {"best_score": best, "covered": bool(state.get("cited")) or best >= self.min_score}

    def format_sources(self, state: State) -> State:
        """Tagged sources for the prompt, and cards for the UI."""
        laws, cases = state["laws"], state["cases"]
        label = {l["rule_id"]: l["label"] for l in laws}
        law_tag = {l["rule_id"]: f"L{i}" for i, l in enumerate(laws, 1)}
        blocks, law_cards, case_cards = [], [], []
        shown: dict[str, str] = {}  # parent -> tag that already shows it
        for i, l in enumerate(laws, 1):
            tag = f"L{i}"
            parts = []
            for p in reversed(l["parents"]):  # outermost first, each only once
                if p["rule_id"] in law_tag:
                    parts.append(f"[Parent] {p['label']}: see [{law_tag[p['rule_id']]}]")
                elif p["rule_id"] in shown:
                    parts.append(f"[Parent] {p['label']}: shown above in [{shown[p['rule_id']]}]")
                else:
                    parts.append(f"[Parent] {body(p['text'])}")
                    shown[p["rule_id"]] = tag
            parts.append(body(l["text"]))
            parts += [f"[Sub-clause] {body(s['text'])}" for s in l["subclauses"]]
            blocks.append(f"[{tag}] {l['label']} · {l['authority']} · current as of {l['last_updated']}\n"
                          + "\n".join(parts))
            heading = re.sub(r"^\([^)]*\)\s*", "", (l.get("heading_path") or [""])[-1])
            words = plain(body(l["text"])).split()
            law_cards.append({"tag": tag, "label": l["label"], "authority": l["authority"],
                              "last_updated": l["last_updated"], "url": l["url"], "cited_in_question": l["cited"],
                              "heading": heading, "summary": " ".join(words[:CARD_WORDS]) + (" …" if len(words) > CARD_WORDS else ""),
                              # the exact text the model saw, for "Read full text"
                              "text": plain(body(l["text"])),
                              "subclauses": [plain(body(s["text"])) for s in l["subclauses"]],
                              "parents": [{"label": p["label"], "text": plain(body(p["text"]))}
                                          for p in reversed(l["parents"]) if p["rule_id"] not in law_tag]})
        tags = {c["chunk_id"]: f"C{i}" for i, c in enumerate(cases, 1)}  # C1 = best
        for c in reversed(cases):  # strongest case last
            tag = tags[c["chunk_id"]]
            head = f"[{tag}] {c['citation']} · {WEIGHT.get(c['authority'], c['authority'])} · outcome: {c['outcome']}"
            warn = [f"applied {id_label(n['clause'])} as worded in the {n['text_as_of']} text; "
                    f"that text has since {'been removed' if n['status'] == 'removed' else 'changed'}"
                    for n in c.get("version_notes", [])]
            if warn:
                head += " · NOTE: " + "; ".join(warn)
            text = body(c["text"])
            if c["conclusion"]:
                text += f"\nConclusion: {c['conclusion']}"
            if c["applies_to"]:
                text += "\nApplies: " + ", ".join(f"{label[r]} [{law_tag[r]}]" for r in c["applies_to"])
            blocks.append(f"{head}\n{text}")
        for c in cases:
            quote = " ".join(re.split(r"(?<=[.;])\s+", body(c["text"]))[:2])
            case_cards.append({"tag": tags[c["chunk_id"]], "citation": c["citation"],
                               "weight": WEIGHT.get(c["authority"], c["authority"]), "outcome": c["outcome"],
                               "categories": c["categories"], "applies_to": [label[r] for r in c["applies_to"]],
                               "quote": quote, "section": c["section"], "url": c["url"],
                               "version_notes": c.get("version_notes", []),
                               "text": plain(body(c["text"])), "conclusion": plain(c["conclusion"])})
        more = [{"citation": c["citation"], "weight": WEIGHT.get(c["authority"], c["authority"]),
                 "outcome": c["outcome"], "url": c["url"]} for c in state.get("more_cases", [])]
        return {"sources": "\n\n".join(blocks),
                "cards": {"related_laws": law_cards, "related_cases": case_cards, "more_cases": more}}

    def run(self, question: str) -> State:
        """All search steps in order, without the LLM (for testing)."""
        state: State = {"question": question}
        for step in (self.read_citations, self.search_laws, self.add_parents, self.search_cases,
                     self.coverage_check, self.format_sources):
            state.update(step(state))
        return state

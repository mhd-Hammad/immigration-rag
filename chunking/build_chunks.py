"""Build parent-child chunks for laws and cases."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
from citations import find_citations, learn_precedent_names, pm_volume_map  # noqa: E402
from linking import LawIndex  # noqa: E402
from terms import build_keywords, legal_terms  # noqa: E402

LAWS = ROOT / "data/processed/laws/laws.jsonl"
CASES = ROOT / "data/processed/cases/cases.jsonl"
VERSIONS = ROOT / "data/processed/map/versions.json"   # from preprocessing/version_map.py
OUT = ROOT / "data/chunks"

LAW_MAX = 400          # split law clauses longer than this (words)
CASE_MIN, CASE_MAX = 250, 400
OVERLAP = 50           # words carried into the next case window
HEADER_LEVELS = 3      # heading levels kept in the embedded header


def words(t: str) -> int:
    return len(t.split())


def path(rid: str) -> list[str]:
    """The id and every level above it: cfr:8:214.2:h:4 -> [cfr:8:214.2, cfr:8:214.2:h, cfr:8:214.2:h:4].
    Lets Qdrant match 'this clause or anything under it' with one filter."""
    p = rid.split(":")
    base = 3 if p[0] == "cfr" else 2   # section level: cfr:8:214.2 / ina:203 / pm:6
    return [":".join(p[:i]) for i in range(min(base, len(p)), len(p) + 1)]


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def split_long(par: str, limit: int) -> list[str]:
    """Split one long paragraph at sentence ends."""
    sents = re.split(r"(?<=[.;:])\s+(?=[A-Z(\"“*])", par)
    out, cur = [], []
    for s in sents:
        if cur and words(" ".join(cur + [s])) > limit:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    return out + ([" ".join(cur)] if cur else [])


def hard_cut(text: str, limit: int) -> list[str]:
    """Last resort for text with no sentence breaks: cut into equal parts under `limit` words."""
    w = text.split()
    n = -(-len(w) // limit)
    size = -(-len(w) // n) if n else len(w)
    return [" ".join(w[i:i + size]) for i in range(0, len(w), size)] or [text]


def merge_tiny(windows: list[str], tiny: int = 40) -> list[str]:
    """Fold very short leftover windows into the previous one."""
    out = []
    for w in windows:
        if out and words(w) < tiny:
            out[-1] = f"{out[-1]} {w}"
        else:
            out.append(w)
    return out


def paragraphs(body: str, limit: int) -> list[str]:
    out = []
    for p in (x.strip() for x in body.split("\n\n")):
        if p:
            for s in (split_long(p, limit) if words(p) > limit else [p]):
                out += hard_cut(s, limit) if words(s) > limit else [s]
    return out


def readable(text: str) -> bool:
    """False for OCR noise such as 'I I' or ',_...l.li'."""
    toks = text.split()
    real = sum(bool(re.fullmatch(r"[A-Za-z][a-z'’]+[.,;:)]?", t)) for t in toks)
    return len(toks) >= 15 and real / len(toks) >= 0.5


# --- Laws ---
def law_chunks(laws: list[dict]) -> list[dict]:
    by_id = {r["rule_id"]: r for r in laws}

    def nearest_record(rid: str) -> dict | None:
        p = rid.split(":")
        for i in range(len(p) - 1, 1, -1):
            r = by_id.get(":".join(p[:i]))
            if r:
                return r
        return None

    out = []
    for r in laws:
        body = r["text"].split("\n\n", 1)[-1] if r["text"].startswith("## ") else r["text"]
        if re.fullmatch(r"\s*(?:\([0-9A-Za-z]{1,6}\)(?:-\([0-9A-Za-z]{1,6}\))?\s*)?\[Reserved\]\.?\s*", body):
            continue  # placeholder with no content
        parent = nearest_record(r["rule_id"])
        parent_id = parent["rule_id"] if parent else None  # nearest record above that has text
        header = f"{r['label']} — {' › '.join(r['heading_path'][-HEADER_LEVELS:])}"
        if words(body) <= LAW_MAX:
            pieces = [body]
        else:
            pieces, cur = [], []
            for p in paragraphs(body, LAW_MAX):
                if cur and words(" ".join(cur + [p])) > LAW_MAX:
                    pieces.append("\n\n".join(cur))
                    cur = []
                cur.append(p)
            pieces += ["\n\n".join(cur)] if cur else []
        for i, piece in enumerate(pieces):
            out.append({
                "chunk_id": f"{r['rule_id']}#{i}", "rule_id": r["rule_id"], "path": path(r["rule_id"]),
                "parent_id": parent_id,
                "piece": i, "pieces": len(pieces),
                "label": r["label"], "heading_path": r["heading_path"], "source": r["source"],
                "authority": r["authority"], "categories": r["categories"], "forms": r["forms"],
                "cites_ids": r["cites_ids"],
                "parent_cites_ids": [c for c in (parent or {}).get("cites_ids", []) if c not in r["cites_ids"]],
                "keywords": r["keywords"], "version_year": r["version_year"], "last_updated": r["last_updated"],
                "url": r["url"], "text": f"{header}\n\n{piece}", "words": words(piece),
            })
    return out


# --- Cases ---
def case_chunks(cases: list[dict]) -> list[dict]:
    index = LawIndex.load()
    prec_case = {s: c["case_id"] for c in cases for s in c.get("self_ids", [])}
    by_doc: dict[str, list[dict]] = {}
    for c in cases:
        by_doc.setdefault(c["case_id"], []).append(c)
    doc_text = {k: "\n".join(s["text"] for s in v) for k, v in by_doc.items()}
    names = learn_precedent_names(doc_text.values())
    vols = {k: pm_volume_map(t) for k, t in doc_text.items()}
    version_notes = json.loads(VERSIONS.read_text(encoding="utf-8")) if VERSIONS.exists() else {}

    out = []
    for s in cases:
        text = s["text"]
        body = text.split("\n\n", 1)[-1] if text.startswith("## ") else text
        body, _, notes = body.partition("\n\n**Footnotes**\n")
        header = (f"{s['title']} · {s['section']} · {s['decision_year']} · outcome: {s['outcome']}"
                  f" · {', '.join(s['categories']) or 'uncategorized'}")
        windows, cur = [], []
        for p in paragraphs(body, CASE_MAX):
            if cur and words(" ".join(cur)) >= CASE_MIN and words(" ".join(cur + [p])) > CASE_MAX:
                windows.append(" ".join(cur))
                tail = " ".join(" ".join(cur).split()[-OVERLAP:])
                cur = [tail]
            cur.append(p)
        if cur and (not windows or words(" ".join(cur)) > OVERLAP):
            windows.append(" ".join(cur))
        windows = merge_tiny([x for w in windows for x in (hard_cut(w, CASE_MAX) if words(w) > CASE_MAX else [w])])
        if notes.strip():  # footnotes become their own windows; OCR noise is dropped
            windows += [f"Footnotes: {n}" for n in paragraphs(" ".join(notes.split()), CASE_MAX) if readable(n)]
        for i, w in enumerate(windows):
            cites = find_citations(w, names, vols[s["case_id"]])
            ids, targets = [], []
            for c in cites:
                if not c.rule_id:
                    continue
                ids.append(c.rule_id)
                if c.kind in ("prec", "adopted"):
                    t = prec_case.get(c.rule_id)
                else:
                    t = index.resolve(c.rule_id).target
                if t:
                    targets.append(t)
            # Clauses this window cites whose text changed (or moved) after the decision
            vnotes = [n for n in version_notes.get(s["case_id"], []) if n["clause"] in ids]
            targets += [n["current_id"] for n in vnotes if n["status"] == "renumbered"]
            out.append({
                "chunk_id": f"{s['section_id']}~{i}", "case_id": s["case_id"], "parent_id": s["section_id"],
                "section": s["section"], "piece": i, "pieces": len(windows),
                "title": s["title"], "citation": s["citation"], "source": s["source"], "authority": s["authority"],
                "court": s["court"],
                "categories": s["categories"], "forms": s["forms"], "procedure": s["procedure"],
                "outcome": s["outcome"], "decision_year": s["decision_year"], "decision_date": s["decision_date"],
                "cites_ids": list(dict.fromkeys(ids)), "cite_targets": list(dict.fromkeys(targets)),
                "cite_paths": list(dict.fromkeys(x for t in targets for x in path(t))),
                "version_notes": vnotes,
                # keywords for this window only, not the whole section
                "keywords": build_keywords(s["title"], None, s["categories"], s["forms"], legal_terms(w),
                                           list(dict.fromkeys(c.label for c in cites if c.rule_id))),
                "url": s["url"],
                "text": f"{header}\n\n{w}", "words": words(w),
            })
    return out


def stats(name: str, chunks: list[dict]) -> None:
    w = sorted(c["words"] for c in chunks)
    split = Counter(c["parent_id"] if name == "cases" else c["rule_id"] for c in chunks if c["pieces"] > 1)
    print(f"{name}: {len(chunks)} chunks · words min {w[0]}, median {w[len(w) // 2]}, max {w[-1]} · "
          f"{'sections' if name == 'cases' else 'clauses'} split into pieces: {len(split)}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    laws, cases = read(LAWS), read(CASES)
    lc, cc = law_chunks(laws), case_chunks(cases)
    for name, rows in (("law_chunks.jsonl", lc), ("case_chunks.jsonl", cc)):
        (OUT / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    stats("laws", lc)
    stats("cases", cc)


if __name__ == "__main__":
    main()

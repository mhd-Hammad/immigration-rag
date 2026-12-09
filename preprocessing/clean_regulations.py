"""Clean 8 CFR and 20 CFR sections into labeled law records."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
from citations import find_citations  # noqa: E402
from internal_refs import regulation_refs  # noqa: E402
from terms import build_keywords, categories, forms, legal_terms  # noqa: E402

OUT = ROOT / "data/processed/laws/regulations.jsonl"

# Sections kept: the ones our cases cite
SELECTION = {
    8: {"103.2": None, "103.3": None, "103.4": None, "103.5": None, "103.8": None, "106.4": None,
        "204.5": None, "204.12": None, "205.1": None, "205.2": None, "214.1": None,
        "214.2": {"e", "h", "l", "o"}, "214.6": None, "245.1": None, "245.2": None, "245.25": None,
        "248.1": None, "274a.1": None, "274a.2": None, "274a.12": None},
    20: "656.* 655.700-655.760",
}
SECTION_CATEGORIES = {
    "103.2": ["procedure"], "103.3": ["procedure"], "103.4": ["procedure"], "103.5": ["procedure"],
    "103.8": ["procedure"], "106.4": ["premium processing"], "204.5": ["I-140"], "204.12": ["EB-2", "NIW"],
    "205.1": ["revocation"], "205.2": ["revocation"], "214.1": ["nonimmigrant"], "214.6": ["TN"],
    "245.1": ["I-485"], "245.2": ["I-485"], "245.25": ["I-485", "AC21"], "248.1": ["change of status"],
    "274a.1": ["I-9"], "274a.2": ["I-9"], "274a.12": ["employment authorization"],
}
PARAGRAPH_CATEGORIES = {("214.2", "e"): ["E-2"], ("214.2", "h"): ["H-1B"], ("214.2", "l"): ["L-1"],
                        ("214.2", "o"): ["O-1"], ("204.5", "h"): ["EB-1A"], ("204.5", "i"): ["EB-1B"],
                        ("204.5", "j"): ["EB-1C"], ("204.5", "k"): ["EB-2"], ("204.5", "l"): ["EB-3"]}

TYPES = ["lower", "digit", "roman", "upper", "idigit", "iroman"]
ROMAN_VALS = {"i": 1, "v": 5, "x": 10}
DESIG = re.compile(r"^\s*\(\s*(<I>)?\s*([0-9A-Za-z]{1,6})\s*(</I>)?\s*\)\s*")
HEAD_AFTER = re.compile(r"^<I>(.*?)</I>\s*(?:[—–-]+\s*)?")


def roman_to_int(s: str) -> int | None:
    if not s or any(c not in ROMAN_VALS for c in s):
        return None
    total, prev = 0, 0
    for c in reversed(s):
        v = ROMAN_VALS[c]
        total = total - v if v < prev else total + v
        prev = max(prev, v)
    return total


def kinds(tok: str, italic: bool) -> set[str]:
    if italic:
        return {"idigit"} if tok.isdigit() else ({"iroman"} if roman_to_int(tok) else set())
    out = set()
    if tok.isdigit():
        out.add("digit")
    if re.fullmatch(r"[a-z]{1,2}", tok) and (len(tok) == 1 or tok[0] == tok[1]):
        out.add("lower")
    if roman_to_int(tok):
        out.add("roman")
    if re.fullmatch(r"[A-Z]{1,2}", tok):
        out.add("upper")
    return out


def value(tok: str, kind: str) -> int:
    if kind in ("digit", "idigit"):
        return int(tok)
    if kind in ("roman", "iroman"):
        return roman_to_int(tok) or 0
    base = ord(tok[0].lower()) - ord("a") + 1
    return base + 26 * (len(tok) - 1)  # "aa" follows "z"


def _placeable(stack: list[tuple[str, str]], tok: str, italic: bool) -> bool:
    return assign(stack, tok, italic, None) >= 0


def assign(stack: list[tuple[str, str]], tok: str, italic: bool, nxt: tuple[str, bool] | None) -> int:
    """Return the level for tok given the current stack of (kind, token)."""
    ks = kinds(tok, italic)
    depth = len(stack)
    child_kind = TYPES[depth] if depth < len(TYPES) else None
    first = {"lower": "a", "digit": "1", "roman": "i", "upper": "A", "idigit": "1", "iroman": "i"}
    child_ok = child_kind in ks and tok == first[child_kind]
    sibling_level = None
    for level in range(depth - 1, -1, -1):
        kind, prev = stack[level]
        if kind in ks and value(tok, kind) == value(prev, kind) + 1:
            sibling_level = level
            break
    if child_ok and sibling_level is not None:
        if nxt is None:
            return depth
        as_child = stack + [(child_kind, tok)]
        sib_kind = stack[sibling_level][0]
        as_sibling = stack[:sibling_level] + [(sib_kind, tok)]
        child_fits = _placeable(as_child, *nxt)
        sibling_fits = _placeable(as_sibling, *nxt)
        if sibling_fits and not child_fits:
            return sibling_level      # e.g. 204.5(h)(5) then "(i) Outstanding professors" then "(1)"
        return depth                  # e.g. 214.2(h)(2) then "(i)" then "(A)"
    if child_ok:
        return depth
    if sibling_level is not None:
        return sibling_level
    return -1  # no consistent place; caller treats it as text


def clean_text(fragment: str) -> str:
    fragment = re.sub(r"<I>(.*?)</I>", r"*\1*", fragment, flags=re.S)
    fragment = re.sub(r"<E T=\"\d+\">(.*?)</E>", r"*\1*", fragment, flags=re.S)
    fragment = re.sub(r"<[^>]+>", " ", fragment)
    fragment = re.sub(r"\*\s*\*", "", fragment)
    text = " ".join(fragment.split())
    return re.sub(r"\s+([,.;:)])", r"\1", text)


def table_md(table_xml: str) -> str:
    rows = []
    for tr in re.findall(r"<TR>(.*?)</TR>", table_xml, re.S):
        cells = [clean_text(c).replace("|", "/") for c in re.findall(r"<T[HD][^>]*>(.*?)</T[HD]>", tr, re.S)]
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    w = max(len(r) for r in rows)
    rows = [r + [""] * (w - len(r)) for r in rows]
    return "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * w] + ["| " + " | ".join(r) + " |" for r in rows[1:]])


UNPLACED: list[str] = []  # designations whose depth could not be worked out (reported at the end)

FR_DATE = re.compile(r"(\d+)\s+FR\s+(\d+),\s+([A-Z][a-z]{2,4})\.?\s+(\d{1,2}),\s+(\d{4})")


def amendment_history(section_xml: str) -> list[dict]:
    hist = []
    for cita in re.findall(r"<CITA[^>]*>(.*?)</CITA>", section_xml, re.S):
        for m in FR_DATE.finditer(re.sub(r"<[^>]+>", "", cita)):
            mon = m.group(3)[:3]
            try:
                d = datetime.strptime(f"{mon} {m.group(4)} {m.group(5)}", "%b %d %Y").date().isoformat()
            except ValueError:
                continue
            hist.append({"date": d, "title": f"{m.group(1)} FR {m.group(2)}", "affected": []})
    return sorted({h["date"] + h["title"]: h for h in hist}.values(), key=lambda h: h["date"])


def wanted_sections(title: int, xml: str) -> list[tuple[str, str]]:
    found = re.findall(r'<DIV8 N="§ ([\d.a-z]+)"', xml)
    if title == 8:
        return [(s, s) for s in found if s in SELECTION[8]]
    keep = []
    for s in found:
        part, _, num = s.partition(".")
        if part == "656" or (part == "655" and num.isdigit() and 700 <= int(num) <= 760):
            keep.append((s, s))
    return keep


def parse_section(title: int, sec: str, xml: str, current_as_of: str, all_paras: bool = False) -> list[dict]:
    start = xml.find(f'<DIV8 N="§ {sec}"')
    body = xml[start: xml.find("</DIV8>", start)]
    head = clean_text(re.search(r"<HEAD>(.*?)</HEAD>", body, re.S).group(1))
    head = re.sub(rf"^§\s*{re.escape(sec)}\s*", "", head)
    history = amendment_history(body)
    last_amended = history[-1]["date"] if history else ""
    keep_paras = SELECTION[8].get(sec) if title == 8 and not all_paras else None

    # Collect paragraph blocks (P and tables) in order.
    blocks = re.findall(r"(<P>.*?</P>|<GPOTABLE.*?</GPOTABLE>|<TABLE.*?</TABLE>)", body, re.S)
    # Pre-scan designation chains so the ambiguity rule can look one token ahead.
    chains = []
    for b in blocks:
        rest, chain = b[3:-4] if b.startswith("<P>") else "", []
        while True:
            m = DESIG.match(rest)
            if not m:
                break
            chain.append((m.group(2), bool(m.group(1))))
            rest = rest[m.end():]
            h = HEAD_AFTER.match(rest)
            if h and DESIG.match(rest[h.end():]):
                rest = rest[h.end():]
        chains.append(chain)
    flat = [t for ch in chains for t in ch]  # (token, italic)

    records: dict[str, dict] = {}
    order: list[str] = []
    stack: list[tuple[str, str]] = []
    headings: dict[int, str] = {}
    cursor = 0
    current_key = None
    for b, chain in zip(blocks, chains):
        if not b.startswith("<P>"):
            if current_key:
                records[current_key]["blocks"].append(table_md(b))
            continue
        rest = b[3:-4]
        for tok, italic in chain:
            cursor += 1
            nxt = flat[cursor] if cursor < len(flat) else None
            level = assign(stack, tok, italic, nxt)
            if level < 0:
                UNPLACED.append(f"{title} CFR {sec}: ({tok}) after {[t for _, t in stack]}")
                break
            kind = next(k for k in TYPES if k in kinds(tok, italic)) if level >= len(TYPES) else TYPES[level]
            stack = stack[:level] + [(kind, tok)]
            headings = {k: v for k, v in headings.items() if k < level}
            m = DESIG.match(rest)
            rest = rest[m.end():]
            h = HEAD_AFTER.match(rest)
            if h:
                headings[level] = clean_text(h.group(1)).rstrip(".")
                if DESIG.match(rest[h.end():]):  # "(1) <I>Heading</I>—(i) ..." : step past the heading
                    rest = rest[h.end():]
        parts = [t for _, t in stack]
        if not parts and not chain:
            parts = []  # section intro text
        if keep_paras and (not parts or parts[0] not in keep_paras):
            current_key = None
            continue
        key = ":".join(parts)
        if key not in records:
            records[key] = {"parts": parts, "headings": dict(headings), "blocks": []}
            order.append(key)
        current_key = key
        records[key]["blocks"].append(clean_text(b[3:-4]))

    out = []
    for key in order:
        rec = records[key]
        parts = rec["parts"]
        label = f"{title} CFR {sec}" + "".join(f"({p})" for p in parts)
        rule_id = ":".join(["cfr", str(title), sec] + parts)
        heading_path = [f"§ {sec} {head}"] + [
            f"({parts[i]}) {rec['headings'][i]}" for i in range(len(parts)) if i in rec["headings"]]
        body_text = "\n\n".join(x for x in rec["blocks"] if x)
        cites = find_citations(body_text)
        internal = regulation_refs(body_text, title, sec)
        cite_ids = list(dict.fromkeys([c.rule_id for c in cites if c.rule_id] + [rid for _, rid in internal]))
        cite_ids = [c for c in cite_ids if c != rule_id]
        cats = list(dict.fromkeys(
            SECTION_CATEGORIES.get(sec, ["PERM"] if sec.startswith("656") else (["H-1B", "LCA"] if sec.startswith("655") else []))
            + (PARAGRAPH_CATEGORIES.get((sec, parts[0]), []) if parts else [])
            + categories("", cite_ids)))
        text = f"## {label}\n*{' › '.join(heading_path)}*\n\n{body_text}"
        aliases = [label.replace(" CFR ", " C.F.R. § ", 1), f"{title} CFR {sec}"] + heading_path
        out.append({
            "rule_id": rule_id, "label": label, "source": f"{title} CFR", "authority": "regulation",
            "heading_path": heading_path, "categories": cats, "forms": forms(body_text), "text": text,
            "cites_ids": cite_ids, "cites_raw": [c.raw for c in cites] + [raw for raw, _ in internal],
            "keywords": build_keywords(label, aliases, cats, forms(body_text), legal_terms(body_text),
                                       list(dict.fromkeys(c.label for c in cites if c.rule_id))),
            # Text is current eCFR text; FR dates kept as history
            "last_updated": current_as_of,
            "version_year": int(current_as_of[:4]),
            "current_as_of": current_as_of,
            "last_amended_listed": last_amended,
            "versions": [{"label": label, "from": None, "to": None}],
            "update_history": history,
            "url": f"https://www.ecfr.gov/current/title-{title}/section-{sec}",
            "chars": len(body_text),
        })
    return out


def current_as_of(xml: str) -> str:
    m = re.search(r"<AMDDATE>\s*([A-Za-z]{3})\.?\s+(\d{1,2}),\s+(\d{4})", xml)
    return datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%b %d %Y").date().isoformat() if m else ""


def main() -> None:
    records, unplaced = [], 0
    for title in (8, 20):
        xml = (ROOT / f"data/raw/ecfr/ECFR-title{title}.xml").read_text(encoding="utf-8")
        as_of = current_as_of(xml)
        secs = wanted_sections(title, xml)
        for sec, _ in secs:
            records += parse_section(title, sec, xml, as_of)
        print(f"{title} CFR: {len(secs)} sections, current as of {as_of}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(f"{len(records)} records -> {OUT.relative_to(ROOT)}")
    print(f"designations that could not be placed: {len(UNPLACED)}")
    for u in UNPLACED[:12]:
        print("   ", u)


if __name__ == "__main__":
    main()

"""Clean Policy Manual chapters into labeled law records."""

from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
from citations import find_citations  # noqa: E402
from terms import build_keywords, categories, forms, legal_terms  # noqa: E402

RAW = ROOT / "data/raw/policy_manual"
OUT = ROOT / "data/processed/laws/policy_manual.jsonl"

FILE_RE = re.compile(r"volume-(\d+)-part-([a-z]+)-chapter-(\d+)")
H2_RE = re.compile(r"^([A-Z])\.\s+(.*)$")         # "B. Exceptional Ability"
H3_RE = re.compile(r"^(\d+)\.\s+(.*)$")           # "1. Eligibility"
H4_RE = re.compile(r"^([a-z])\.\s+(.*)$")         # "a. Some topic"
END_SECTIONS = {"Footnotes", "Resources", "Appendices", "Updates"}

# (volume, part) -> base categories for every record in that part.
PART_CATEGORIES = {
    (1, "B"): ["procedure"], (1, "E"): ["procedure"], (2, "A"): ["nonimmigrant"],
    (2, "L"): ["L-1"], (2, "M"): ["O-1"], (2, "P"): ["TN"],
    (6, "E"): ["PERM"], (6, "F"): [], (7, "A"): ["I-485"], (7, "B"): ["I-485"],
    (7, "E"): ["I-485", "AC21"], (8, "J"): ["fraud/misrepresentation"],
}
# Chapter-level categories for Vol 6 Part F (one classification per chapter).
CHAPTER_CATEGORIES = {(6, "F", 1): ["EB-1A", "EB-1B", "EB-1C", "EB-2", "EB-3"],  # purpose and background
                      (6, "F", 2): ["EB-1A"], (6, "F", 3): ["EB-1B"], (6, "F", 4): ["EB-1C"],
                      (6, "F", 5): ["EB-2"], (6, "F", 6): ["EB-2", "NIW"], (6, "F", 7): ["EB-3"]}


# --- HTML -> Markdown ---
def inline(node) -> str:
    """Inline Markdown for a node: bold, italics, footnote markers, links as plain text."""
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    if node.name == "sup":
        txt = node.get_text(strip=True)
        return f" {txt}" if re.fullmatch(r"\[\d+\]", txt) else txt
    if node.name in ("ul", "ol", "table"):
        return ""  # rendered as blocks by the caller
    if node.name == "br":
        return "\n"
    inner = "".join(inline(c) for c in node.children)
    if re.fullmatch(r"\s*\[\d+\]\s*", inner):
        return f" {inner.strip()}"  # footnote marker wrapped in <strong>/<a>: keep as plain " [n]"
    if node.name in ("strong", "b") and inner.strip():
        return f"**{inner.strip()}** "
    if node.name in ("em", "i") and inner.strip():
        return f"*{inner.strip()}* "
    return inner


def tidy(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([,.;:)])", r"\1", text)          # "204.5(k) ." -> "204.5(k)."
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\*\*\s+\*\*", " ", text)
    return text.strip()


def render_list(lst: Tag, depth: int = 0) -> list[str]:
    lines = []
    for i, li in enumerate(lst.find_all("li", recursive=False), 1):
        bullet = f"{i}." if lst.name == "ol" else "-"
        lines.append("  " * depth + f"{bullet} {tidy(inline(li))}")
        for sub in li.find_all(["ul", "ol"], recursive=False):
            lines += render_list(sub, depth + 1)
    return lines


def render_table(table: Tag) -> list[str]:
    rows = []
    for tr in table.find_all("tr"):
        cells = [tidy(inline(c)).replace("|", "/") for c in tr.find_all(["th", "td"])]
        if cells:
            rows.append(cells)
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return out


def footnotes(content: Tag) -> dict[str, str]:
    notes = {}
    for anchor in content.find_all(id=re.compile(r"^footnote-\d+$")):
        n = anchor["id"].split("-")[1]
        holder = anchor.find_parent(["li", "p", "div"]) or anchor.parent
        notes[n] = tidy(re.sub(r"^\[\^?\s*\d+\]\s*", "", tidy(inline(holder))))
    return notes


def update_history(soup: BeautifulSoup) -> list[dict]:
    """Dated policy changes from the page's Updates tab (one div.pm-updates per change)."""
    history = []
    for item in soup.find_all("div", class_="pm-updates"):
        t = item.find("time")
        title_el = item.find(class_="pm-resource__update_header")
        more = item.find("a", class_="btn--anchor")
        history.append({
            "date": (t.get("datetime", "") if t else "")[:10],
            "title": " ".join(title_el.get_text(" ").split())[:200] if title_el else "",
            "affected": [s.get_text(strip=True) for s in item.find_all("span", class_="citation")],
            "details_url": more["href"] if more and more.get("href") else "",
        })
    return history


# --- Chapter -> records ---
def clean_chapter(path: Path) -> list[dict]:
    vol, part, chap = FILE_RE.search(path.stem).groups()
    vol, part, chap = int(vol), part.upper(), int(chap)
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    content = soup.find(id="book-content")
    title = " ".join((soup.find("h1") or soup.title).get_text(" ").split())
    notes = footnotes(content)
    chapter_label = f"{vol} USCIS-PM {part}.{chap}"
    history = update_history(soup)
    # Changes that affected this chapter (an update with no affected list applies to the whole part).
    mine = [h for h in history if not h["affected"] or chapter_label in h["affected"]]
    last = max((h["date"] for h in mine if h["date"]), default="")
    base_cats = PART_CATEGORIES.get((vol, part), []) + CHAPTER_CATEGORIES.get((vol, part, chap), [])

    records: list[dict] = []
    cur = {"h2": None, "h2_title": None, "h3": None, "h3_title": None, "h4": None, "h4_title": None}
    blocks: list[str] = []

    def flush() -> None:
        body = "\n\n".join(b for b in blocks if b.strip())
        blocks.clear()
        if not body:
            return
        parts_ = [p for p in (cur["h2"], cur["h3"], cur["h4"]) if p]
        label = chapter_label + "".join(f"({p})" for p in parts_)
        rule_id = ":".join(["pm", str(vol), part, str(chap)] + parts_)
        heading_path = [title] + [f"{cur[k]}. {cur[k + '_title']}" for k in ("h2", "h3", "h4") if cur[k]]
        # Headings that had no letter/number (rare) are kept as titles under the current label.
        refs = sorted(set(re.findall(r"\[(\d+)\]", body)), key=int)
        fn = {n: notes.get(n, "") for n in refs}
        cites = find_citations(body + "\n" + "\n".join(fn.values()))
        cite_ids = list(dict.fromkeys(c.rule_id for c in cites if c.rule_id and c.rule_id != rule_id))
        cite_labels = list(dict.fromkeys(c.label for c in cites if c.rule_id))
        cats = list(dict.fromkeys(base_cats + categories("", cite_ids)))
        form_list = forms(body)
        terms_ = legal_terms(body)
        text = f"## {label} — {heading_path[-1]}\n*{' › '.join(heading_path)}*\n\n{body}"
        aliases = [label.replace("USCIS-PM", "USCIS Policy Manual"),
                   f"Volume {vol}, Part {part}, Chapter {chap}"] + heading_path[1:]
        records.append({
            "rule_id": rule_id,
            "label": label,
            "source": "USCIS Policy Manual",
            "authority": "policy",
            "heading_path": heading_path,
            "categories": cats,
            "forms": form_list,
            "text": text,
            "footnotes": fn,
            "missing_footnotes": [n for n in refs if n not in notes],
            "cites_ids": cite_ids,
            "cites_raw": [c.raw for c in cites],
            "keywords": build_keywords(label, aliases, cats, form_list, terms_, cite_labels),
            "last_updated": last,
            "version_year": int(last[:4]) if last else None,
            "versions": [{"label": label, "from": None, "to": None}],
            "update_history": mine,
            "url": f"https://www.uscis.gov/policy-manual/{path.stem}",
            "chars": len(body),
        })

    for el in content.find_all(["h2", "h3", "h4", "p", "ul", "ol", "table"]):
        if el.name in ("h2", "h3", "h4"):
            heading = " ".join(el.get_text(" ").split())
            if el.name == "h2" and heading in END_SECTIONS:
                flush()
                break
            flush()
            if el.name == "h2":
                m = H2_RE.match(heading)
                cur.update(h2=m.group(1) if m else None, h2_title=m.group(2) if m else heading,
                           h3=None, h3_title=None, h4=None, h4_title=None)
            elif el.name == "h3":
                m = H3_RE.match(heading)
                cur.update(h3=m.group(1) if m else None, h3_title=m.group(2) if m else heading,
                           h4=None, h4_title=None)
            else:
                m = H4_RE.match(heading)
                cur.update(h4=m.group(1) if m else None, h4_title=m.group(2) if m else heading)
                if not m:  # unlettered h4: keep as a bold line, not a new label
                    cur.update(h4=None, h4_title=None)
                    blocks.append(f"**{heading}**")
            continue
        # Skip blocks rendered as part of an enclosing list or table.
        if el.find_parent(["ul", "ol", "table"]) is not None:
            continue
        if el.name in ("ul", "ol"):
            blocks.append("\n".join(render_list(el)))
        elif el.name == "table":
            blocks.append("\n".join(render_table(el)))
        else:
            txt = tidy(inline(el))
            if txt:
                blocks.append(txt)
    flush()
    return records


def main() -> None:
    names = sys.argv[1:]
    files = [RAW / f"{n}.html" for n in names] if names else sorted(RAW.glob("volume-*.html"))
    records = [r for f in files for r in clean_chapter(f)]
    if names:
        for r in records:
            print(r["text"][:600], "\n", {k: r[k] for k in ("rule_id", "categories", "cites_ids", "last_updated")}, "\n")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(f"{len(files)} chapters -> {len(records)} records -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

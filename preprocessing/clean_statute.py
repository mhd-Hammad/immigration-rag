"""Clean INA sections (US Code Title 8) into labeled law records."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
from citations import find_citations, usc8_to_ina  # noqa: E402
from internal_refs import ina_refs  # noqa: E402
from terms import build_keywords, categories, forms, legal_terms  # noqa: E402

USC_XML = ROOT / "data/raw/uscode/usc08.xml"
OUT = ROOT / "data/processed/laws/statute.jsonl"

LEVELS = ["subsection", "paragraph", "subparagraph", "clause", "subclause", "item", "subitem"]

# INA section -> which parts to keep (None = whole section). Chosen from what the cases cite.
KEEP = {
    "101": ["a"], "201": None, "203": None, "204": None, "205": None,
    "212": ["a/5", "a/6/C", "e", "n", "p"], "214": None, "245": None, "248": None,
    "274A": None, "291": None,
}
SECTION_CATEGORIES = {
    "101": ["definitions"], "201": ["worldwide levels"], "203": ["visa preference"], "204": ["I-140"],
    "205": ["revocation"], "212": ["inadmissibility"], "214": ["nonimmigrant"], "245": ["I-485"],
    "248": ["change of status"], "274A": ["I-9"], "291": ["burden of proof"],
}
PREFIX_CATEGORIES = [
    ("212:n", ["H-1B", "LCA"]), ("212:a:5", ["PERM"]), ("212:a:6:C", ["fraud/misrepresentation"]),
    ("212:e", ["J-1 home residency"]), ("214:g", ["H-1B"]), ("214:i", ["H-1B"]), ("214:c:2", ["L-1"]),
    ("204:j", ["AC21"]), ("203:b:1:A", ["EB-1A"]), ("203:b:1:B", ["EB-1B"]), ("203:b:1:C", ["EB-1C"]),
    ("203:b:2", ["EB-2"]), ("203:b:2:B", ["NIW"]), ("203:b:3", ["EB-3"]),
    ("101:a:15:H", ["H-1B"]), ("101:a:15:L", ["L-1"]), ("101:a:15:O", ["O-1"]), ("101:a:15:E", ["E-2"]),
    ("101:a:44", ["L-1", "EB-1C"]), ("101:a:32", ["EB-2"]),
]


def ina_ref(href: str) -> str | None:
    """'/us/usc/t8/s1255/a' -> 'INA 245(a)'; None if not an INA section."""
    m = re.match(r"^/us/usc/t8/s(\d+[a-z]?)((?:/[0-9A-Za-z]+)*)$", href or "")
    if not m:
        return None
    ina = usc8_to_ina().get(m.group(1))
    if not ina:
        return None
    return f"INA {ina}" + "".join(f"({p})" for p in m.group(2).split("/") if p)


def own_text(el: Tag) -> str:
    """Text of the element itself, excluding child levels, with INA numbers added to references."""
    out = []
    for child in el.children:
        if isinstance(child, Tag) and child.name in LEVELS:
            continue  # child levels become their own records
        if isinstance(child, Tag) and child.name in ("sourcecredit", "notes", "note", "toc"):
            continue
        out.append(render(child))
    return " ".join(" ".join(out).split())


def render(node) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    if node.name in ("sourcecredit", "notes", "note"):
        return ""
    if node.name == "ref":
        txt = node.get_text(" ")
        ina = ina_ref(node.get("href", ""))
        return f"{txt} [{ina}]" if ina else txt
    if node.name == "heading":
        return f"**{node.get_text(' ').strip()}**"
    if node.name == "num":
        return node.get_text(" ").strip()
    if node.name in ("sup",):
        return ""  # footnote call numbers in the Code
    return " ".join(render(c) for c in node.children)


def kept(ina_sec: str, parts: list[str]) -> bool:
    allow = KEEP.get(ina_sec)
    if allow is None:
        return True
    path = "/".join(parts)
    return any(path == a or path.startswith(a + "/") or a.startswith(path + "/") or a == path for a in allow) if parts else False


def main() -> None:
    xml = USC_XML.read_text(encoding="utf-8")
    table = usc8_to_ina()
    usc_for = {ina: usc for usc, ina in table.items()}
    manifest = [json.loads(l) for l in (ROOT / "data/raw/uscode/manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fetched = manifest[-1]["fetched_at"][:10]
    release = re.search(r"xml_usc08@([\d-]+)\.zip", manifest[-1]["url"]).group(1)

    records = []
    for ina_sec in KEEP:
        usc = usc_for[ina_sec]
        start = xml.find(f'identifier="/us/usc/t8/s{usc}"')
        start = xml.rfind("<section", 0, start)
        end = xml.find("</section>", start)
        # sections can contain nested </section>-free content only; find the matching close by depth
        depth, pos = 0, start
        for m in re.finditer(r"<(/?)section\b", xml[start:]):
            depth += -1 if m.group(1) else 1
            if depth == 0:
                end = start + m.end()
                break
        soup = BeautifulSoup(xml[start:end + 20], "html.parser")
        sec_el = soup.find("section")
        sec_heading = " ".join(sec_el.find("heading").get_text(" ").split()) if sec_el.find("heading") else ""
        elements = [sec_el] + sec_el.find_all(LEVELS)
        headings: dict[str, str] = {}
        for el in elements:
            ident = el.get("identifier", "")
            m = re.match(rf"^/us/usc/t8/s{usc}((?:/[0-9A-Za-z]+)*)$", ident)
            if not m:
                continue
            parts = [p for p in m.group(1).split("/") if p]
            h = el.find("heading", recursive=False)
            if h:
                headings["/".join(parts)] = " ".join(h.get_text(" ").split())
            if not kept(ina_sec, parts):
                continue
            body = own_text(el)
            body = re.sub(r"^§\s*\d+[a-z]?\.\s*", "", body)
            body = re.sub(r"\s+([,.;:)])", r"\1", body)  # "[INA 245] ," -> "[INA 245],"
            if len(body.split()) < 3:
                continue
            label = f"INA {ina_sec}" + "".join(f"({p})" for p in parts)
            usc_label = f"8 U.S.C. {usc}" + "".join(f"({p})" for p in parts)
            rule_id = ":".join(["ina", ina_sec] + parts)
            heading_path = [f"INA {ina_sec} ({usc_label.split('(')[0].strip()}) — {sec_heading}"] + [
                f"({parts[i]}) {headings['/'.join(parts[:i + 1])]}" for i in range(len(parts))
                if "/".join(parts[:i + 1]) in headings]
            cites = find_citations(body)
            ref_ids = [":".join(["ina"] + re.findall(r"INA (\w+)", r)[0:1] + re.findall(r"\(([0-9A-Za-z]+)\)", r))
                       for r in re.findall(r"\[(INA [^\]]+)\]", body)]
            internal = ina_refs(body, ina_sec, parts)
            cite_ids = list(dict.fromkeys([c.rule_id for c in cites if c.rule_id] + ref_ids + [r for _, r in internal]))
            cite_ids = [c for c in cite_ids if c != rule_id]
            joined = ":".join([ina_sec] + parts)
            cats = list(SECTION_CATEGORIES.get(ina_sec, []))
            for prefix, cs in PREFIX_CATEGORIES:
                p = prefix.split(":")
                if joined.split(":")[: len(p)] == p:
                    cats += cs
            cats = list(dict.fromkeys(cats + categories("", cite_ids)))
            text = f"## {label} ({usc_label})\n*{' › '.join(heading_path)}*\n\n{body}"
            aliases = [usc_label, usc_label.replace("U.S.C. ", "U.S.C. § "), f"section {ina_sec}" + "".join(f"({p})" for p in parts) + " of the Act"]
            records.append({
                "rule_id": rule_id, "label": label, "source": "INA", "authority": "statute",
                "heading_path": heading_path, "categories": cats, "forms": forms(body), "text": text,
                "cites_ids": cite_ids, "cites_raw": [c.raw for c in cites] + re.findall(r"\[(INA [^\]]+)\]", body),
                "keywords": build_keywords(label, aliases, cats, forms(body), legal_terms(body),
                                           list(dict.fromkeys(c.label for c in cites if c.rule_id))),
                "last_updated": fetched, "version_year": int(fetched[:4]),
                "current_as_of": f"US Code release point {release}",
                "versions": [{"label": label, "from": None, "to": None}],
                "update_history": [],
                "url": f"https://uscode.house.gov/view.xhtml?req=granuleid:USC-prelim-title8-section{usc}&num=0&edition=prelim",
                "chars": len(body),
            })
    # Merge repeated designations (e.g. two (I) in INA 204(a)(1)(B)(i))
    merged: dict[str, dict] = {}
    for r in records:
        if r["rule_id"] in merged:
            m = merged[r["rule_id"]]
            m["text"] += "\n\n" + r["text"].split("\n\n", 1)[-1]
            m["cites_ids"] = list(dict.fromkeys(m["cites_ids"] + r["cites_ids"]))
            m["cites_raw"] += r["cites_raw"]
            m["chars"] += r["chars"]
            m.setdefault("notes", []).append("designation repeated in the US Code; texts merged")
        else:
            merged[r["rule_id"]] = r
    records = list(merged.values())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(f"{len(KEEP)} INA sections -> {len(records)} records -> {OUT.relative_to(ROOT)} (release point {release})")


if __name__ == "__main__":
    main()

"""Clean cases into section records with citations and a citation line."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
sys.path.insert(0, str(ROOT / "ingestion"))
from citations import find_citations, learn_precedent_names, pm_volume_map  # noqa: E402
from terms import build_keywords, categories, forms, legal_terms  # noqa: E402

MANIFESTS = ROOT / "data/processed/manifests"
OUT_CASES = ROOT / "data/processed/cases/cases.jsonl"

AAO_CATEGORY = {"EB-2/NIW": ["EB-2", "NIW"]}  # AAO topic -> our category names (others map 1:1)
HEADER_NOISE = re.compile(r"^(U\.S\.\s*Citizenship|and Immigration|Services|Non-Precedent Decision of the|"
                          r"Administrative Appeals Office|In Re:|Date:|MATTER OF)\b", re.I)
HEADING = re.compile(r"^(?P<num>[IVX]{1,5}|[A-H]|\d{1,2})\s*\.\s+(?P<title>[A-Z][^\n]{1,90})$")
ROMAN_TOP = re.compile(r"^[IVX]{1,5}$")
COURT_TOP = {"BACKGROUND", "FACTUAL BACKGROUND", "PROCEDURAL BACKGROUND", "PROCEDURAL HISTORY", "FACTS",
             "LEGAL STANDARD", "LEGAL STANDARDS", "STANDARD OF REVIEW", "DISCUSSION", "ANALYSIS",
             "CONCLUSION", "OPINION", "ORDER", "JURISDICTION", "LEGAL FRAMEWORK", "STATUTORY FRAMEWORK"}
# Standard AAO closing notice (adds a false INA 240 citation)
BOILERPLATE = re.compile(r"possible ineligibility for future visas or other immigration benefits|"
                         r"issuance of a Form I-862,?\s*Notice to Appear|Those proceedings may result in",
                         re.I)
OCR_TEXT_FIXES = [(re.compile(r"\bofthe\b"), "of the"), (re.compile(r"\bANAL\s?YS[rI]S\b"), "ANALYSIS"),
                  (re.compile(r"\bburden ofproof\b"), "burden of proof"), (re.compile(r"\(b\)\s*\(6\)"), ""),
                  (re.compile(r"\bUSC(?:TS|1S|JS|lS|US|ES|[!/|]S)(?![A-Za-z])"), "USCIS"),  # OCR misreads of USCIS
                  (re.compile(r"\b(SPECIAL|[Ss]pecial)\s+(TY|ty)\b"), r"\1\2")]           # "SPECIAL TY OCCUPATION"

# Court abbreviations for citation lines (CourtListener court_id -> Bluebook)
COURT_ABBR = {"dcd": "D.D.C.", "cand": "N.D. Cal.", "flsd": "S.D. Fla.", "ned": "D. Neb.", "utd": "D. Utah",
              "mad": "D. Mass.", "vaed": "E.D. Va.", "mied": "E.D. Mich.", "nyed": "E.D.N.Y.", "gand": "N.D. Ga.",
              "ord": "D. Or.", "cod": "D. Colo.", "med": "D. Me.", "txsd": "S.D. Tex.", "ilnd": "N.D. Ill.",
              "cadc": "D.C. Cir.", "ca2": "2d Cir.", "ca4": "4th Cir.", "ca5": "5th Cir.", "ca7": "7th Cir.",
              "ca8": "8th Cir.", "ca11": "11th Cir."}
# CourtListener data fixes: same opinion listed twice, and a district opinion filed under the D.C. Circuit
DUPLICATE_OPINIONS = {4416771}  # = 7254413, Sagarwala v. Cissna, 387 F. Supp. 3d 56 (D.D.C. 2019)
COURT_FIX = {7254413: ("dcd", "District Court, District of Columbia")}  # docket "18-2860 (RC)" is D.D.C.
MONTHS = ["Jan.", "Feb.", "Mar.", "Apr.", "May", "June", "July", "Aug.", "Sept.", "Oct.", "Nov.", "Dec."]


def cite_date(iso: str) -> str:
    """'2026-11-02' -> 'Nov. 2, 2026'; a bare year stays as is."""
    if len(iso) < 10:
        return iso
    return f"{MONTHS[int(iso[5:7]) - 1]} {int(iso[8:10])}, {iso[:4]}"
# AAO PDF text layer has "users" for "USCIS"; keep real uses ("end users", "number of users")
USERS = re.compile(r"\busers\b")
REAL_USERS = re.compile(r"(?:\bend[\s-]|\b(?:unique|few|potential|eventual|SME|customers,|companies,|alert\[ed\])\s+"
                        r"|\b(?:thousands|number)\s+of\s+)$")


def fix_users(text: str) -> str:
    return USERS.sub(lambda m: m.group(0) if REAL_USERS.search(text[max(0, m.start() - 30):m.start()]) else "USCIS",
                     text)


def fix_ocr(text: str) -> str:
    for pat, rep in OCR_TEXT_FIXES:
        text = pat.sub(rep, text)
    return text


# --- PDF -> blocks (paragraphs) with footnotes separated by font size ---
def pdf_blocks(path: Path) -> tuple[list[dict], str]:
    doc = pymupdf.open(path)
    pages = [p.get_text("dict") for p in doc]
    sizes = Counter()
    for pg in pages:
        for b in pg["blocks"]:
            for ln in b.get("lines", []):
                for sp in ln["spans"]:
                    sizes[round(sp["size"])] += len(sp["text"].strip())
    body_size = sizes.most_common(1)[0][0] if sizes else 12
    blocks = []
    first_page_text = doc[0].get_text() if len(doc) else ""
    for pno, pg in enumerate(pages):
        for b in pg["blocks"]:
            lines = []
            span_sizes = []
            for ln in b.get("lines", []):
                t = "".join(sp["text"] for sp in ln["spans"])
                if t.strip():
                    lines.append(t.strip())
                    span_sizes += [sp["size"] for sp in ln["spans"] if sp["text"].strip()]
            if not lines:
                continue
            text = " ".join(lines)
            text = re.sub(r"(\w)- (\w)", r"\1\2", text) if re.search(r"\w- \w", text) and False else text
            text = " ".join(text.split())
            if len(text) <= 2 or re.fullmatch(r"\d{1,3}", text):
                continue  # page numbers, redaction-box OCR noise ("•", "I")
            if pno == 0 and HEADER_NOISE.match(text):
                continue
            if pno >= len(pages) - 2 and BOILERPLATE.search(text):
                continue  # standard closing notice
            avg = sum(span_sizes) / len(span_sizes)
            blocks.append({"text": fix_users(fix_ocr(text)), "page": pno + 1, "footnote": avg < body_size - 1.0,
                           "lines": len(lines)})
    return blocks, first_page_text


def split_sections(blocks: list[dict]) -> list[dict]:
    """Group blocks into top-level sections by roman-numeral headings."""
    has_roman = any((m := HEADING.match(b["text"])) and ROMAN_TOP.match(m.group("num")) and not b["footnote"]
                    for b in blocks)
    sections = [{"name": "INTRODUCTION" if has_roman else "FULL", "body": [], "notes": []}]
    for b in blocks:
        m = HEADING.match(b["text"]) if not b["footnote"] and b["lines"] <= 2 else None
        if m and len(b["text"].split()) <= 14:
            num, title = m.group("num"), m.group("title").strip()
            if has_roman and ROMAN_TOP.match(num):
                sections.append({"name": title.upper().rstrip("."), "heading": f"{num}. {title}", "body": [], "notes": []})
                continue
            level = "###" if num.isalpha() else "####"
            sections[-1]["body"].append(f"{level} {num}. {title}")
            continue
        (sections[-1]["notes"] if b["footnote"] else sections[-1]["body"]).append(b["text"])
    return [s for s in sections if s["body"] or s["notes"]]


# --- Outcomes ---
def aao_outcome(text: str) -> tuple[str, list[str]]:
    orders = [o.strip() for o in re.findall(r"ORDER:\s*([^.]{3,160}\.)", text)]
    found = []
    for o in orders:
        low = o.lower()
        if "sustained" in low:
            found.append("sustained")
        elif "withdrawn" in low or "remanded" in low:
            found.append("remanded")
        elif "granted" in low:
            found.append("granted")
        elif "dismissed" in low or "rejected" in low:
            found.append("dismissed")
        elif "denied" in low:
            found.append("denied")
    uniq = list(dict.fromkeys(found))
    return (uniq[0] if len(uniq) == 1 else ("mixed" if uniq else "unknown")), orders


def aao_procedure(header: str, orders: list[str]) -> str:
    joined = " ".join(orders).lower()
    if re.search(r"Motion on", header, re.I) or "motion" in joined:
        if "reopen" in joined and "reconsider" in joined:
            return "motion to reopen and reconsider"
        return "motion to reopen" if "reopen" in joined else ("motion to reconsider" if "reconsider" in joined else "motion")
    if re.search(r"Certification of", header, re.I):
        return "certification"
    return "appeal"


COURT_OUTCOME = [
    (re.compile(r"\b(?:AFFIRMED|affirm the (?:district court|judgment))", re.I), "affirmed"),
    (re.compile(r"\b(?:REVERSED|reverse the (?:district court|judgment))", re.I), "reversed"),
    (re.compile(r"\b(?:VACATED|REMANDED|vacate[sd]?\b[^.]{0,80}remand|remand(?:ed)? to (?:the )?(?:agency|USCIS))", re.I), "vacated/remanded"),
    (re.compile(r"grants?\b[^.]{0,60}\b(?:defendants?|government|USCIS)['’]?s?\b[^.]{0,30}motion", re.I), "agency won"),
    (re.compile(r"denies?\b[^.]{0,60}\bplaintiffs?['’]?s?\b[^.]{0,30}motion", re.I), "agency won"),
    (re.compile(r"grants?\b[^.]{0,60}\bplaintiffs?['’]?s?\b[^.]{0,30}motion", re.I), "petitioner won"),
    (re.compile(r"\bDISMISSED\b|dismiss(?:es|ed)? the (?:complaint|petition|case)", re.I), "dismissed"),
]


def court_outcome(text: str) -> tuple[str, str]:
    """Inferred with fixed patterns from the opening and closing of the opinion; keeps the sentence."""
    for part in (text[-2500:], text[:2500]):
        for rx, label in COURT_OUTCOME:
            m = rx.search(part)
            if m:
                s = part.rfind(".", 0, m.start()) + 1
                e = part.find(".", m.end())
                return label, " ".join(part[s: e + 1 if e > 0 else len(part)].split())[:300]
    return "unknown", ""


# --- Court opinion text with line structure ---
def court_lines(data: dict) -> list[str]:
    for field in ("html_with_citations", "html", "plain_text", "xml_harvard", "xml_scan", "html_lawbox", "html_columbia"):
        raw = data.get(field) or ""
        if raw.strip():
            raw = re.sub(r"<(?:br|/p|/div|/h\d|/blockquote|/li)[^>]*>", "\n", raw, flags=re.I)
            raw = re.sub(r"<[^>]+>", "", raw)
            raw = re.sub(r"&nbsp;|&#160;", " ", raw).replace("&amp;", "&").replace("&quot;", '"').replace("&#39;", "'")
            lines = [" ".join(l.split()) for l in raw.splitlines()]
            lines = [re.sub(r"\s?\*\d{1,4}\b", "", l) for l in lines if l]   # star paging "*767"
            return [l for l in lines if l]
    return []


def court_sections(lines: list[str]) -> list[dict]:
    def top(line: str) -> str | None:
        clean = re.sub(r"^[IVX]{1,5}\.\s+", "", line).strip().rstrip(".:").upper()
        if clean in COURT_TOP and len(line) < 40:
            return clean
        return None

    has_top = any(top(l) for l in lines)
    sections = [{"name": "INTRODUCTION" if has_top else "FULL", "body": [], "notes": []}]
    for l in lines:
        t = top(l)
        if t:
            sections.append({"name": t, "heading": l, "body": [], "notes": []})
        elif HEADING.match(l) and len(l.split()) <= 12:
            sections[-1]["body"].append(f"### {l}")
        else:
            sections[-1]["body"].append(fix_ocr(l))
    return [s for s in sections if s["body"]]


# --- Records ---
def court_authority(court: str) -> str:
    if "Supreme Court of the United States" in court:
        return "supreme"
    if "Court of Appeals" in court:
        return "circuit"
    return "district"


def make_records(doc: dict, sections: list[dict], full_text: str, names: dict) -> list[dict]:
    vols = pm_volume_map(full_text)
    doc_cites = find_citations(full_text, names, vols)
    doc_ids = [c.rule_id for c in doc_cites if c.rule_id]
    detected = categories(full_text, doc_ids, min_phrase_hits=2)
    cats = list(dict.fromkeys(doc["base_categories"] + detected))
    out = []
    for i, s in enumerate(sections):
        body = "\n\n".join(s["body"])
        notes = "\n".join(f"[^{n.split(' ', 1)[0]}] {n.split(' ', 1)[1]}" if re.match(r"^\d{1,3}\s", n) else n
                          for n in s["notes"])
        text_for_cites = body + ("\n" + notes if notes else "")
        cites = find_citations(text_for_cites, names, vols)
        section_id = f"{doc['case_id']}#{i}-{re.sub(r'[^A-Z]+', '-', s['name']).strip('-')}"
        cite_ids, cite_labels = [], []
        for c in cites:
            if not c.rule_id:
                continue
            cite_ids.append(c.rule_id)
            cite_labels.append(c.label)
        cite_ids = list(dict.fromkeys(cite_ids))
        heading = s.get("heading", s["name"].title())
        title_line = f"## {doc['title']} — {heading}"
        meta_line = (f"*{doc['source_label']} · {doc['decision_date']} · {', '.join(cats) or 'uncategorized'}"
                     f" · {doc['procedure']} · outcome: {doc['outcome']}*")
        text = f"{title_line}\n{meta_line}\n\n{body}" + (f"\n\n**Footnotes**\n{notes}" if notes else "")
        f = forms(text_for_cites) or doc.get("forms", [])
        out.append({
            "case_id": doc["case_id"], "section_id": section_id, "section": s["name"], "section_index": i,
            "source": doc["source"], "authority": doc["authority"], "court": doc.get("court", ""),
            "title": doc["title"], "citation": doc["citation"], "categories": cats, "forms": f,
            "procedure": doc["procedure"], "outcome": doc["outcome"], "outcome_text": doc.get("outcome_text", ""),
            "outcome_method": doc.get("outcome_method", "stated"),
            "decision_date": doc["decision_date"], "decision_year": doc["decision_year"],
            "text": text, "cites_ids": cite_ids, "cites_raw": [c.raw for c in cites],
            "keywords": build_keywords(doc["title"], doc.get("aliases", []), cats, f, legal_terms(text_for_cites),
                                       list(dict.fromkeys(cite_labels))),
            "self_ids": doc.get("self_ids", []),
            "url": doc["url"], "words": len(text.split()),
        })
    return out


def main() -> None:
    aao = [json.loads(l) for l in (MANIFESTS / "aao.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # Precedent manifest is re-read from raw so newly fetched precedents are included.
    prec_rows = [json.loads(l) for l in (ROOT / "data/raw/precedents/manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    # Files excluded in dedupe.py (e.g. a decision whose pages have no text layer).
    excluded = {e["file"] for e in json.loads((ROOT / "data/processed/reports/dedupe_report.json")
                                              .read_text(encoding="utf-8")).get("excluded", [])}
    prec_rows = [r for r in {r["url"]: r for r in prec_rows}.values() if r["file"] not in excluded]
    court = [json.loads(l) for l in (MANIFESTS / "courtlistener.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Load texts once (needed to learn precedent names across the whole collection).
    docs = []
    for r in aao:
        blocks, first = pdf_blocks(ROOT / "data/raw/aao/pdfs" / r["file"])
        full = " ".join(b["text"] for b in blocks)
        outcome, orders = aao_outcome(full)
        header = " ".join(first.split())[:600]
        docs.append(({"case_id": f"aao-{r['file'][:-4]}", "source": "AAO", "authority": "non-precedent",
                      "source_label": "AAO non-precedent decision", "title": f"AAO {r['category']} decision {r['file'][:-4]}",
                      "base_categories": AAO_CATEGORY.get(r["category"], [r["category"]]),
                      "procedure": aao_procedure(header, orders), "outcome": outcome, "outcome_text": " | ".join(orders),
                      "decision_date": r["decision_date"], "decision_year": int(r["decision_date"][:4]),
                      "citation": f"AAO Non-Precedent Decision, {r['category']} (AAO {cite_date(r['decision_date'])}),"
                                  f" No. {r['file'][:-4].split('_')[-1]}",
                      "url": r["url"], "forms": forms(header)}, split_sections(blocks), full))
    for r in prec_rows:
        blocks, first = pdf_blocks(ROOT / "data/raw/precedents/pdfs" / r["file"])
        full = " ".join(b["text"] for b in blocks)
        if r["kind"] == "precedent":
            vol, page = r["citation"].split()[0], r["citation"].split()[-1]
            self_id, case_id = f"prec:{vol}:{page}", f"prec-{vol}-{page}"
            year = int(r.get("year") or 0)
            name = r["name"]
            if name.isupper():  # "CHRISTO'S" -> "Christo's" (str.title() would give "Christo'S")
                name = re.sub(r"[A-Za-z]+('[A-Za-z]+)?", lambda m: m.group(0)[0].upper() + m.group(0)[1:].lower(), name)
            label = f"Matter of {name}, {r['citation']}"
        else:
            m = re.search(r"Adopted Decision (\d{4}|\d{2})\s*-\s*(\d{1,4})", r["citation"])
            yr = m.group(1) if len(m.group(1)) == 4 else ("20" + m.group(1) if int(m.group(1)) < 50 else "19" + m.group(1))
            self_id, case_id = f"adopted:{yr}:{m.group(2).zfill(2)}", f"adopted-{yr}-{m.group(2).zfill(2)}"
            ym = re.search(r"\((?:AAO\s+)?[A-Za-z.]+\s+\d{1,2},\s+(\d{4})\)", r["citation"])
            year = int(ym.group(1)) if ym else int(yr)
            label = r["citation"]
        citation = f"{label} ({r['decided_by']} {year})" if r["kind"] == "precedent" and r.get("decided_by") else label
        docs.append(({"case_id": case_id, "source": "precedent" if r["kind"] == "precedent" else "adopted",
                      "authority": r["precedent_status"], "source_label": "AAO precedent decision" if r["kind"] == "precedent" else "AAO adopted decision",
                      "title": label, "citation": citation, "base_categories": [], "procedure": "precedent", "outcome": "n/a",
                      "decision_date": str(year), "decision_year": year, "url": r["url"], "self_ids": [self_id],
                      "aliases": [r["name"], r["citation"]]}, split_sections(blocks), full))
    for r in court:
        if r["opinion_id"] in DUPLICATE_OPINIONS:
            continue
        if r["opinion_id"] in COURT_FIX:
            r = dict(r, court_id=COURT_FIX[r["opinion_id"]][0], court=COURT_FIX[r["opinion_id"]][1])
        data = json.loads((ROOT / f"data/raw/courtlistener/opinions/{r['opinion_id']}.json").read_text(encoding="utf-8"))
        lines = court_lines(data)
        full = " ".join(lines)
        outcome, sentence = court_outcome(full)
        abbr = COURT_ABBR.get(r["court_id"], r["court"])
        if r.get("citation"):   # "Intel Corp. v. USCIS, 739 F. Supp. 3d 762 (N.D. Cal. 2024)"
            citation = f"{r['case_name']}, {r['citation'][0]} ({abbr} {r['date_filed'][:4]})"
        else:                   # no reporter yet: docket number and full date
            docket = re.sub(r"^(?:Civil\s+Action\s+)?No\.?\s*", "", r["docket_number"] or "", flags=re.I)
            citation = f"{r['case_name']}, No. {docket} ({abbr} {cite_date(r['date_filed'])})"
        docs.append(({"case_id": f"court-{r['opinion_id']}", "source": "court", "authority": court_authority(r["court"]),
                      "court": r["court"], "source_label": r["court"], "title": r["case_name"], "citation": citation,
                      "base_categories": r["relevant_categories"], "procedure": "lawsuit", "outcome": outcome,
                      "outcome_text": sentence, "outcome_method": "inferred",
                      "decision_date": r["date_filed"], "decision_year": int(r["date_filed"][:4]), "url": r["url"],
                      "aliases": [r.get("docket_number") or ""] + (r.get("citation") or [])}, court_sections(lines), full))

    names = learn_precedent_names(full for _, _, full in docs)
    records = []
    for doc, sections, full in docs:
        records += make_records(doc, sections, full, names)

    OUT_CASES.parent.mkdir(parents=True, exist_ok=True)
    OUT_CASES.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(f"{len(docs)} documents -> {len(records)} case sections -> {OUT_CASES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

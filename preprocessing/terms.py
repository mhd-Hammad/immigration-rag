"""Categories, forms, and keywords from a fixed term list."""

from __future__ import annotations

import re

# --- Categories ---
# (rule_id prefix, category). A citation at or below the prefix counts.
CITATION_CATEGORIES = [
    ("cfr:8:214.2:h", "H-1B"), ("ina:101:a:15:H:i:b", "H-1B"), ("ina:214:i", "H-1B"),
    ("cfr:8:214.2:h:9:iv", "H-4"),
    ("cfr:8:214.2:l", "L-1"), ("ina:101:a:15:L", "L-1"), ("ina:214:c:2", "L-1"),
    ("cfr:8:214.2:o", "O-1"), ("ina:101:a:15:O", "O-1"),
    ("cfr:8:214.6", "TN"),
    ("cfr:8:214.2:e", "E-2"), ("ina:101:a:15:E", "E-2"),
    ("ina:203:b:1:A", "EB-1A"), ("cfr:8:204.5:h", "EB-1A"),
    ("ina:203:b:1:B", "EB-1B"), ("cfr:8:204.5:i", "EB-1B"),
    ("ina:203:b:1:C", "EB-1C"), ("cfr:8:204.5:j", "EB-1C"),
    ("ina:203:b:2", "EB-2"), ("cfr:8:204.5:k", "EB-2"),
    ("ina:203:b:2:B", "NIW"), ("cfr:8:204.5:k:4:ii", "NIW"), ("prec:26:884", "NIW"),
    ("ina:203:b:3", "EB-3"), ("cfr:8:204.5:l", "EB-3"),
    ("cfr:20:656", "PERM"), ("ina:212:a:5:A", "PERM"),
    ("ina:204:j", "AC21"), ("cfr:8:245.25", "AC21"), ("ac21", "AC21"),
    ("ina:245", "I-485"), ("cfr:8:245", "I-485"),
]

PHRASE_CATEGORIES = [
    (r"\bH-?[1lI]B\b", "H-1B"),                       # OCR often writes "H-lB"
    (r"\bH-?4\b", "H-4"),
    (r"\bL-?1[AB]?\b|\bintracompany\s+transferee", "L-1"),
    (r"\bO-?1[AB]?\b", "O-1"),
    (r"\bTN\s+(?:status|classification|nonimmigrant|visa|professional)|\bUSMCA\b|\bNAFTA\s+professional", "TN"),
    (r"\bE-?2\b(?!\s*[-–]?\d)|\btreaty\s+investor", "E-2"),
    (r"\bEB-?1A\b|\balien\s+of\s+extraordinary\s+ability\b(?=[^.]{0,80}(?:I-140|immigrant|first\s+preference))", "EB-1A"),
    (r"\bEB-?1B\b|\boutstanding\s+(?:professor|researcher)", "EB-1B"),
    (r"\bEB-?1C\b|\bmultinational\s+(?:executive|manager)", "EB-1C"),
    (r"\bEB-?2\b|\badvanced\s+degree\s+professional|\bsecond\s+preference", "EB-2"),
    (r"\bNIW\b|\bnational\s+interest\s+waiver", "NIW"),
    (r"\bEB-?3\b|\bskilled\s+worker|\bthird\s+preference|Alien\s+Workers?\s+\(Professional\)|\bProfessionals?\s+and\s+Other\s+Workers", "EB-3"),
    (r"\bPERM\b|\blabor\s+certification|\bETA[-\s]?9089\b|\bSchedule\s+A\b", "PERM"),
    (r"\bAC21\b|\bAmerican\s+Competitiveness\s+in\s+the\s+Twenty-First|\bportability\b", "AC21"),
    (r"\badjustment\s+of\s+status\b|\bI-485\b", "I-485"),
]
PHRASE_CATEGORIES = [(re.compile(p, re.I if "H-" not in p and "TN" not in p else 0), c) for p, c in PHRASE_CATEGORIES]

# Words added to the keyword field for each category, so a search for any of them matches.
CATEGORY_ALIASES = {
    "H-1B": "H-1B H1B specialty occupation",
    "H-4": "H-4 H4 dependent spouse",
    "L-1": "L-1 L1 L-1A L-1B intracompany transferee",
    "O-1": "O-1 O1 extraordinary ability nonimmigrant",
    "TN": "TN USMCA NAFTA professional",
    "E-2": "E-2 E2 treaty investor",
    "EB-1A": "EB-1A EB-1 EB1 extraordinary ability first preference",
    "EB-1B": "EB-1B EB-1 outstanding professor researcher",
    "EB-1C": "EB-1C EB-1 multinational executive manager",
    "EB-2": "EB-2 EB2 second preference advanced degree exceptional ability",
    "NIW": "NIW national interest waiver EB-2",
    "EB-3": "EB-3 EB3 third preference skilled worker professional",
    "PERM": "PERM labor certification ETA-9089 Schedule A",
    "AC21": "AC21 portability same or similar occupational classification",
    "I-485": "I-485 adjustment of status green card",
}


def categories(text: str, cite_ids: list[str] | None = None, min_phrase_hits: int = 1) -> list[str]:
    """Categories from citations (any one citation counts) plus phrases (min hits)."""
    found: dict[str, None] = {}
    for rid in cite_ids or []:
        parts = rid.split(":")
        for prefix, cat in CITATION_CATEGORIES:
            p = prefix.split(":")
            if parts[: len(p)] == p:
                found[cat] = None
    for rx, cat in PHRASE_CATEGORIES:
        if cat not in found and len(rx.findall(text)) >= min_phrase_hits:
            found[cat] = None
    return list(found)


# --- Forms ---
FORM_NUMBERS = r"(129|140|485|765|290B|539|797|94|9|526|360|907|131|824|601|212)"
FORM_RE = re.compile(r"\bForm\s+[Il1|][-‐–]\s?" + FORM_NUMBERS + r"\b|\bI[-‐–]" + FORM_NUMBERS + r"\b")
OTHER_FORMS_RE = re.compile(r"\bETA[-\s]?(9089|750|9035|9141)\b")


def forms(text: str) -> list[str]:
    found: dict[str, None] = {}
    for m in FORM_RE.finditer(text):
        found[f"I-{m.group(1) or m.group(2)}"] = None
    for m in OTHER_FORMS_RE.finditer(text):
        found[f"ETA-{m.group(1)}"] = None
    return list(found)


# --- Legal terms of art ---
LEGAL_TERMS = [
    "specialty occupation", "employer-employee relationship", "prevailing wage", "labor condition application",
    "labor certification", "Schedule A", "ability to pay", "same or similar occupational classification",
    "extraordinary ability", "sustained national or international acclaim", "final merits determination",
    "original contributions", "major significance", "national importance", "substantial merit",
    "well positioned", "on balance", "exceptional ability", "advanced degree", "foreign equivalent degree",
    "specialized knowledge", "managerial capacity", "executive capacity", "function manager",
    "qualifying relationship", "doing business", "new office", "cap-exempt", "H-1B cap",
    "six-year", "maximum period of stay", "extension of stay", "change of status", "change of employer",
    "amended petition", "priority date", "portability", "adjustment of status", "unauthorized employment",
    "maintenance of status", "245(k)", "request for evidence", "notice of intent to deny",
    "preponderance of the evidence", "burden of proof", "motion to reopen", "motion to reconsider",
    "premium processing", "Kazarian", "Dhanasar", "Chawathe", "beneficiary's qualifications",
    "itinerary", "third-party worksite", "joint employer", "successor-in-interest", "dual intent",
    "membership", "published material", "judging", "high salary", "leading or critical role", "awards",
    "commercial success", "display", "expert opinion letters", "recommendation letters",
]
_TERM_RES = [(t, re.compile(r"\b" + re.escape(t).replace(r"\ ", r"[\s-]+") + r"\b", re.I)) for t in LEGAL_TERMS]


def legal_terms(text: str) -> list[str]:
    return [t for t, rx in _TERM_RES if rx.search(text)]


# --- Keyword string for the BM25 index ---
def build_keywords(label: str = "", aliases: list[str] | None = None, cats: list[str] | None = None,
                   form_list: list[str] | None = None, terms: list[str] | None = None,
                   cited_labels: list[str] | None = None) -> str:
    parts: list[str] = []
    if label:
        parts.append(label)
    parts += aliases or []
    for c in cats or []:
        parts.append(CATEGORY_ALIASES.get(c, c))
    parts += form_list or []
    parts += terms or []
    parts += cited_labels or []
    seen, out = set(), []
    for p in parts:  # de-duplicate while keeping order
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return " | ".join(out)

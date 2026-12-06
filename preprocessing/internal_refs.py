"""Resolve cross-references inside laws that do not name the title."""

from __future__ import annotations

import re

from citations import LEVELS, _fix_token, _parse_tail

TAIL = r"((?:\s*\(\s*[0-9A-Za-z]{1,6}\s*\))+)"
REG_PARA = re.compile(r"\bparagraphs?\s+" + TAIL + r"((?:\s*(?:,|and|or|through)\s*" + TAIL + r")*)"
                      r"(?:\s+of\s+this\s+section)?", re.I)
REG_SECTION = re.compile(r"§§?\s*(\d{1,4}\.\d{1,4}[a-z]?)" + r"((?:\s*\(\s*[0-9A-Za-z]{1,6}\s*\))*)")
INA_SUB = re.compile(r"\b(subsection|paragraph|subparagraph|clause)s?\s+" + TAIL, re.I)
EXTRA_TAILS = re.compile(TAIL)


def regulation_refs(text: str, title: int, section: str) -> list[tuple[str, str]]:
    out = []
    for m in REG_PARA.finditer(text):
        tails = [m.group(1)] + EXTRA_TAILS.findall(m.group(2) or "")
        for t in tails:
            parts = _parse_tail(t, "cfr")
            if parts and re.fullmatch(r"[a-z]{1,2}", parts[0]):   # absolute paragraph path within the section
                out.append((m.group(0).strip(), ":".join(["cfr", str(title), section] + parts)))
    for m in REG_SECTION.finditer(text):
        # "§ 214.2(h)" without a title: same title as the record (8 CFR cites 8 CFR, 20 CFR cites 20 CFR)
        if re.search(r"\d\s*(?:C\.?F\.?R\.?|CFR)\s*$", text[max(0, m.start() - 12): m.start()]):
            continue  # already a full citation handled by the citation reader
        parts = _parse_tail(m.group(2), "cfr")
        out.append((m.group(0).strip(), ":".join(["cfr", str(title), m.group(1)] + parts)))
    return out


LEVEL_INDEX = {"subsection": 0, "paragraph": 1, "subparagraph": 2, "clause": 3}


def ina_refs(text: str, section: str, own_parts: list[str]) -> list[tuple[str, str]]:
    """Relative INA references resolved against the record's own position (own_parts)."""
    out = []
    for m in INA_SUB.finditer(text):
        # skip references to other sections: "subsection (a) of section 1255 of this title"
        after = text[m.end(): m.end() + 40]
        if re.match(r"\s*of\s+(?:section|this\s+title|title)", after) and not re.match(r"\s*of\s+this\s+section", after):
            continue
        level = LEVEL_INDEX[m.group(1).lower()]
        # Parse from the referenced level: "subparagraph (B)" starts at the capital-letter level.
        toks = re.findall(r"\(\s*([0-9A-Za-z]{1,6})\s*\)", m.group(2))
        levels = LEVELS["ina"][level:]
        parts = [_fix_token(t, levels[i] if i < len(levels) else "") for i, t in enumerate(toks)]
        prefix = own_parts[:level] if level <= len(own_parts) else None
        if prefix is None:
            continue
        out.append((m.group(0).strip(), ":".join(["ina", section] + prefix + parts)))
    return out

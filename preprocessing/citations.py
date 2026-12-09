"""Read legal citations and turn each into a standard rule_id."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USC_XML = ROOT / "data/raw/uscode/usc08.xml"
USC_INA_CACHE = ROOT / "data/processed/map/usc8_to_ina.json"


@dataclass
class Citation:
    raw: str            # text as written
    kind: str           # cfr | ina | usc | ac21 | pm | prec
    rule_id: str | None  # standard ID, None if it can't be resolved
    label: str          # clean, human-readable label
    start: int = 0      # character offset in the searched text
    notes: list[str] = field(default_factory=list)


# --- US Code title 8 section -> INA section, from each section's source credit ("§204") ---
@lru_cache(maxsize=1)
def usc8_to_ina() -> dict[str, str]:
    if USC_INA_CACHE.exists():
        return json.loads(USC_INA_CACHE.read_text(encoding="utf-8"))
    xml = USC_XML.read_text(encoding="utf-8")
    table: dict[str, str] = {}
    for m in re.finditer(r'<section\b([^>]*)identifier="/us/usc/t8/s(\d+)([a-z]?)"[^>]*>\s*<num[^>]*>[^<]*</num>\s*(?:<heading>([^<]*)</heading>)?', xml):
        attrs, num, letter, heading = m.group(1), m.group(2), m.group(3), m.group(4) or ""
        usc = num + letter
        # The INA is codified at 8 U.S.C. 1101 onward; lower numbers are other acts.
        if int(num) < 1101:
            continue
        # Repealed or transferred sections keep their old INA credit; skip them.
        if re.search(r"status=\"(repealed|transferred)", attrs) or re.search(r"Repealed|Transferred|Omitted", heading):
            continue
        credit = re.search(r"<sourceCredit[^>]*>(.*?)</sourceCredit>", xml[m.end(): m.end() + 400000], re.S)
        if not credit:
            continue
        text = re.sub(r"<[^>]+>", "", credit.group(1))
        # INA sections are credited to the Act of June 27, 1952, ch. 477.
        if "ch. 477" not in text[:200]:
            continue
        sec = re.search(r"§\s*(\d+[A-Z]?)", text)
        if sec:
            table[usc] = sec.group(1)
    USC_INA_CACHE.parent.mkdir(parents=True, exist_ok=True)
    USC_INA_CACHE.write_text(json.dumps(table, indent=0, sort_keys=True), encoding="utf-8")
    return table


# --- Designation tails: "(h)(4)(iii)(A)" with OCR repair by position ---
ROMAN = re.compile(r"^(?=[ivxl]+$)m*(c[md]|d?c{0,3})(x[cl]|l?x{0,3})(i[xv]|v?i{0,3})$")
LEVELS = {  # expected kind of each level after the section number
    "cfr": ["lower", "digit", "roman", "upper", "digit", "roman"],
    "ina": ["lower", "digit", "upper", "roman", "ROMAN", "lower"],
    "pm": ["upper", "digit", "lower", "roman"],
}
TAIL = r"(?:\s*\(\s*[0-9A-Za-z]{1,6}\s*\))*"


def _fix_token(tok: str, expected: str) -> str:
    """Repair common OCR swaps only where the expected level makes the fix safe."""
    if expected == "digit":
        return tok.translate(str.maketrans({"l": "1", "I": "1", "i": "1", "O": "0", "o": "0"}))
    if expected == "lower" and tok == "1":
        return "l"  # e.g. 8 CFR 214.2(1) is OCR for 214.2(l), the L-1 paragraph
    if expected == "lower" and re.fullmatch(r"[A-Z]", tok):
        return tok.lower()  # e.g. "204.5(K)(2)" -> 204.5(k)(2)
    if expected == "upper" and re.fullmatch(r"[a-z]", tok):
        return tok.upper()  # e.g. "101(a)(15)(o)(i)" -> 101(a)(15)(O)(i)
    if expected == "upper" and tok == "8":
        return "B"  # e.g. "F.2(8)(1)" is OCR for "F.2(B)(1)"
    if expected == "roman":
        # Regulation/statute numbering never reaches "l" (50); an "l" here is OCR for "i".
        fixed = tok.replace("l", "i")
        return fixed if "l" in tok and ROMAN.match(fixed) else tok
    return tok


def _parse_tail(tail: str, scheme: str) -> list[str]:
    toks = re.findall(r"\(\s*([0-9A-Za-z]{1,6})\s*\)", tail)
    for i, t in enumerate(toks):  # "8 C.F.R. § 204.5(h)(3) (2006)": a year is the edition, not a paragraph
        if re.fullmatch(r"(?:19|20)\d\d", t):
            toks = toks[:i]
            break
    levels = LEVELS.get(scheme, [])
    return [_fix_token(t, levels[i] if i < len(levels) else "") for i, t in enumerate(toks)]


def _expand_range(parts: list[str], after: str) -> list[list[str]]:
    """'204.5(k)(1)-(3)' -> [(k)(1), (k)(2), (k)(3)]. Only simple numeric or letter ranges."""
    m = re.match(r"\s*(?:-|–|through)\s*\(\s*([0-9A-Za-z]{1,4})\s*\)", after)
    if not m or not parts:
        return [parts]
    lo, hi = parts[-1], m.group(1)
    if lo.isdigit() and hi.isdigit() and 0 < int(hi) - int(lo) <= 12:
        return [parts[:-1] + [str(n)] for n in range(int(lo), int(hi) + 1)]
    if len(lo) == len(hi) == 1 and lo.isalpha() and hi.isalpha() and 0 < ord(hi) - ord(lo) <= 12:
        return [parts[:-1] + [chr(c)] for c in range(ord(lo), ord(hi) + 1)]
    return [parts]


def _label(base: str, parts: list[str]) -> str:
    return base + "".join(f"({p})" for p in parts)


# --- Text repair applied only to a working copy used for matching ---
OCR_FIXES = [
    (re.compile(r"\b(?:USC1S|USCNS|USCTS|USCJS|USClS|USC\s?IS|USC[!/|]S|users|uscis)(?=\s+Policy\s+Manual)"), "USCIS"),
    (re.compile(r"(Policy\s+Manual)\s*\.\s*(supra)\s*[.,]?"), r"\1, \2,"),     # "Policy Manual. supra." -> ", supra,"
    (re.compile(r"\b([Ss]ections?)(?=\d)"), r"\1 "),                          # "sectionN(b)" -> "section N(b)"
    (re.compile(r"(U\s*\.\s*S\s*\.\s*C\s*\.\s*[§º]{0,2}\s*)[lI]\s?(\d{2,3}[a-z]?)(?=\s*\()"), r"\g<1>1\2"),  # "§ l 101(a)" -> 1101(a)
    (re.compile(r"\bC\s*\.\s*F\s*\.\s*R\b\s*\.?"), "C.F.R."),                 # "C.F.R" without final period
    (re.compile(r"\bMatter\s+of(?=[A-Z])"), "Matter of "),                    # "Matter ofDhanasar"
    (re.compile(r"\b((?:[Ss]ection|INA)\s+\d{1,2})[lI](\d?)(?=\s*\()"), r"\g<1>1\2"),  # "Section 10l(a)" -> 101(a)
    (re.compile(r"\bU\s*\.\s*S\s*\.\s*C\s*\.\s*A?\s*\.?"), "U.S.C. "),
    (re.compile(r"[ºª§]{1,2}|ยง"), lambda m: "§" * len(m.group(0)) if m.group(0) != "ยง" else "§"),
    (re.compile(r"\bI\s*&\s*N\b"), "I&N"),
]


def _prepare(text: str) -> str:
    text = text.replace("\u00a0", " ")
    for pat, rep in OCR_FIXES:
        text = pat.sub(rep, text)
    return text


# --- Patterns ---
SEC = r"(\d{1,4}[a-z]?(?:\.\d{1,4}[a-z]?)?)"
CFR_RE = re.compile(
    r"\b(8|20)\s*(?:C\.F\.R\.|CFR)\s*(?:(§{1,2})|[Pp]arts?|[Ss]ec(?:tion|\.)?)?\s*" + SEC + r"(" + TAIL + r")")
CFR_LIST_RE = re.compile(r"\s*(?:,|and|or|&)\s*(?:§\s*)?(\d{1,4}\.\d{1,4}[a-z]?)(" + TAIL + r")")
USC_RE = re.compile(r"\b8\s*U\.S\.C\.\s*(?:§{1,2})?\s*(\d{3,4}[a-z]?)(" + TAIL + r")")
INA_RE = re.compile(r"\bINA\s*(?:§{1,2}|[Ss]ec(?:tion|\.)?)?\s*(\d{1,3}[A-Z]?)(" + TAIL + r")")
ACT_SECTION_RE = re.compile(  # "section 204(j) of the Act" / "section 203(b)(1)(A)(i)-(iii) of the Act"
    r"\b[Ss]ections?\s+(\d{1,3}[A-Z]?)(" + TAIL + r")(\s*(?:-|–)\s*\(\s*[0-9A-Za-z]{1,6}\s*\))?"
    r"\s+of\s+the\s+(?:Act|INA|Immigration\s+and\s+Nationality\s+Act)\b")
THE_ACT_SECTION_RE = re.compile(  # "Immigration and Nationality Act (the Act) section 203(b)(1)(A)"
    r"\b(?:the\s+Act\)?|Nationality\s+Act)\s*,?\s*(?:§{1,2}|section)\s*(\d{1,3}[A-Z]?)(" + TAIL + r")")
AC21_RE = re.compile(
    r"(?:\bAC21\s*(?:§{1,2}|section)?\s*(\d{3})(" + TAIL + r"))|"
    r"(?:\b[Ss]ection\s+(\d{3})(" + TAIL + r")\s+of\s+(?:AC21|the\s+American\s+Competitiveness))")
PM_RE = re.compile(
    r"\b(?:(\d{1,2})\s*)?USCIS(?:-PM|\s*Policy\s*Manual)\s*,?\s*(?:supra\s*,?\s*)?(?:(\d{1,2})\s*)?(?:a\s*t\s*)?"
    r"([A-Z])\s*\.\s*\(?\s*(\d{1,2})\s*\)?(" + TAIL + r")")                  # also "E.(5)(C)(1)"
PM_LONG_RE = re.compile(
    r"Policy\s+Manual[^.;]{0,30}?Vol(?:ume|\.)?\s*(\d{1,2})\s*,?\s*Part\s+([A-Z])\s*,?\s*Chapter\s+(\d{1,2})")
PREC_RE = re.compile(r"\b(\d{1,2})\s*I&N\s*(?:Dec\.?\s*)?(\d{1,4})\b")
ADOPTED_RE = re.compile(r"\bAdopted\s+Decision\s+(\d{4}|\d{2})\s*-\s*(\d{1,4})\b")  # "Adopted Decision 2018-01"
# Full cite with name, to learn names: "Matter of Dhanasar, 26 I&N Dec. 884"
_NAME = r"([A-Z][\w'’.\-]*(?:\s+[A-Z&][\w'’.\-]*){0,4}(?:\s*,\s*(?:Inc|LLC|Corp|Ltd|Co)\.?)?)"
PREC_NAMED_RE = re.compile(r"(?:Matter\s+of\s+)?" + _NAME + r"\s*,\s*(\d{1,2})\s*I&N\s*(?:Dec\.?\s*)?(\d{1,4})\b")
# Short cite: "Dhanasar, 26 I&N Dec. at 889"
PREC_SHORT_RE = re.compile(r"(?:Matter\s+of\s+)?" + _NAME + r"\s*,\s*(\d{1,2})\s*I&N\s*(?:Dec\.?\s*)?at\b")

# Precedents frequently cited by short form, so they resolve even without an earlier full cite.
KNOWN_PRECEDENTS = {
    "dhanasar": "prec:26:884", "chawathe": "prec:25:369", "simeio solutions": "prec:26:542",
    "skirball cultural center": "prec:25:799", "leacheng international": "prec:26:532",
    "christo's": "prec:26:537", "al wazzan": "prec:25:359",
}


def _prec_key(name: str) -> str:
    name = re.sub(r"^(?:See\s+(?:also\s+|generally\s+)?|Cf\.\s+|In\s+)", "", name.strip())
    name = re.sub(r"^Matter\s+of\s+", "", name)
    return re.sub(r"\s*,?\s*(?:Inc|LLC|Corp|Co|Ltd)\.?$", "", name).replace("’", "'").lower().strip(" .")

# AC21 sections codified in the INA. Others (e.g. 106(a), 106(b), 104(c)) stay ac21:*.
AC21_TO_INA = {("106", "c"): ("204", ["j"])}


def learn_precedent_names(texts) -> dict[str, str]:
    """Collect 'name -> prec id' from full citations across many texts."""
    votes: dict[str, dict[str, int]] = {}
    for text in texts:
        for m in PREC_NAMED_RE.finditer(_prepare(text)):
            key, rid = _prec_key(m.group(1)), f"prec:{m.group(2)}:{m.group(3)}"
            votes.setdefault(key, {}).setdefault(rid, 0)
            votes[key][rid] += 1
    # Keep a name only if one ID clearly wins (avoids "Matter of Ho" style collisions).
    out = {}
    for key, ids in votes.items():
        best, n = max(ids.items(), key=lambda kv: kv[1])
        if n >= 2 and n >= 0.8 * sum(ids.values()) and len(key) >= 3:
            out[key] = best
    return out


def pm_volume_map(text: str) -> dict[tuple[str, str], str]:
    """(part, chapter) -> volume from full Policy Manual citations in a text, for 'supra' forms"""
    out = {}
    for m in PM_RE.finditer(_prepare(text)):
        vol = m.group(1) or m.group(2)
        if vol:
            out.setdefault((m.group(3), m.group(4)), vol)
    return out


def find_citations(text: str, known_names: dict[str, str] | None = None,
                   pm_volumes: dict[tuple[str, str], str] | None = None) -> list[Citation]:
    work = _prepare(text)
    out: list[Citation] = []
    taken: list[tuple[int, int]] = []
    pm_volumes = dict(pm_volumes or {})

    def add(m: re.Match, cit: Citation) -> None:
        cit.start = m.start()
        out.append(cit)
        taken.append((m.start(), m.end()))

    def overlaps(m: re.Match) -> bool:
        return any(s < m.end() and m.start() < e for s, e in taken)

    # Regulations (8 and 20 CFR), including "§§ 204.5(h)(3), 204.5(k)" lists.
    for m in CFR_RE.finditer(work):
        title, sec, tail = m.group(1), m.group(3), m.group(4)
        groups = [(sec, tail, m.end())]
        pos = m.end()
        while m.group(2) == "§§":
            lm = CFR_LIST_RE.match(work, pos)
            if not lm:
                break
            groups.append((lm.group(1), lm.group(2), lm.end()))
            pos = lm.end()
        for s, t, end in groups:
            parts = _parse_tail(t, "cfr")
            for p in _expand_range(parts, work[end:end + 20]):
                add(m, Citation(m.group(0), "cfr", ":".join(["cfr", title, s] + p), _label(f"{title} CFR {s}", p)))

    # US Code title 8 -> INA.
    for m in USC_RE.finditer(work):
        usc, parts = m.group(1), _parse_tail(m.group(2), "ina")
        ina = usc8_to_ina().get(usc)
        if ina:
            add(m, Citation(m.group(0), "ina", ":".join(["ina", ina] + parts), _label(f"INA {ina}", parts),
                            notes=[f"8 U.S.C. {usc} = INA {ina}"]))
        else:
            add(m, Citation(m.group(0), "usc", ":".join(["usc", "8", usc] + parts), _label(f"8 U.S.C. {usc}", parts),
                            notes=["not an INA section"]))

    # AC21 (before INA patterns, which would otherwise read "section 106(c) of ...").
    for m in AC21_RE.finditer(work):
        if overlaps(m):
            continue
        sec = m.group(1) or m.group(3)
        parts = _parse_tail(m.group(2) or m.group(4) or "", "ina")
        key = (sec, parts[0] if parts else "")
        if key in AC21_TO_INA:
            ina, sub = AC21_TO_INA[key]
            add(m, Citation(m.group(0), "ina", ":".join(["ina", ina] + sub + parts[1:]),
                            _label(f"INA {ina}", sub + parts[1:]), notes=[f"AC21 {sec}({parts[0]}) = INA {ina}(j)"]))
        else:
            add(m, Citation(m.group(0), "ac21", ":".join(["ac21", sec] + parts), _label(f"AC21 {sec}", parts)))

    # INA, three ways of writing it.
    for rx in (INA_RE, ACT_SECTION_RE, THE_ACT_SECTION_RE):
        for m in rx.finditer(work):
            if overlaps(m):
                continue
            sec, parts = m.group(1), _parse_tail(m.group(2), "ina")
            add(m, Citation(m.group(0), "ina", ":".join(["ina", sec] + parts), _label(f"INA {sec}", parts)))

    # Policy Manual, short and long forms. Volume can appear before or after "supra".
    for m in PM_RE.finditer(work):
        if overlaps(m):
            continue
        vol = m.group(1) or m.group(2)
        part, chap, parts = m.group(3), m.group(4), _parse_tail(m.group(5), "pm")
        notes = []
        if not vol and (part, chap) in pm_volumes:
            vol = pm_volumes[(part, chap)]       # "supra" short form: volume from an earlier full cite
            notes.append("volume from earlier citation in same text")
        if vol:
            pm_volumes[(part, chap)] = vol
            add(m, Citation(m.group(0), "pm", ":".join(["pm", vol, part, chap] + parts),
                            _label(f"{vol} USCIS-PM {part}.{chap}", parts), notes=notes))
        else:
            add(m, Citation(m.group(0), "pm", None, _label(f"? USCIS-PM {part}.{chap}", parts), notes=["volume missing"]))
    for m in PM_LONG_RE.finditer(work):
        if overlaps(m):
            continue
        vol, part, chap = m.groups()
        add(m, Citation(m.group(0), "pm", f"pm:{vol}:{part}:{chap}", f"{vol} USCIS-PM {part}.{chap}"))

    # Precedent decisions by volume and page; learn names from full cites in this text.
    names = {**(known_names or {}), **KNOWN_PRECEDENTS}
    for m in PREC_NAMED_RE.finditer(work):  # full cites in this same text take priority
        names[_prec_key(m.group(1))] = f"prec:{m.group(2)}:{m.group(3)}"
    for m in PREC_RE.finditer(work):
        if overlaps(m):
            continue
        vol, page = m.groups()
        add(m, Citation(m.group(0), "prec", f"prec:{vol}:{page}", f"{vol} I&N Dec. {page}"))
    # Adopted AAO decisions: "Matter of S-P-, Inc., Adopted Decision 2018-01".
    for m in ADOPTED_RE.finditer(work):
        if overlaps(m):
            continue
        year = m.group(1) if len(m.group(1)) == 4 else ("20" + m.group(1) if int(m.group(1)) < 50 else "19" + m.group(1))
        num = m.group(2).zfill(2)
        add(m, Citation(m.group(0), "adopted", f"adopted:{year}:{num}", f"Adopted Decision {year}-{num}"))
    # Short cites "Dhanasar, 26 I&N Dec. at 889" resolve by name (volume must agree).
    for m in PREC_SHORT_RE.finditer(work):
        if overlaps(m):
            continue
        rid = names.get(_prec_key(m.group(1)))
        if rid and rid.split(":")[1] == m.group(2):
            add(m, Citation(m.group(0), "prec", rid, f"{m.group(2)} I&N Dec. {rid.split(':')[2]}", notes=["short form"]))
        else:
            add(m, Citation(m.group(0), "prec", None, f"{m.group(1)}, {m.group(2)} I&N Dec.", notes=["short form, name unknown"]))

    out.sort(key=lambda c: c.start)
    return out


def is_within(cited_id: str, rule_id: str) -> bool:
    """True if cited_id is rule_id itself or a provision below it (whole-part comparison)."""
    a, b = cited_id.split(":"), rule_id.split(":")
    return a[: len(b)] == b

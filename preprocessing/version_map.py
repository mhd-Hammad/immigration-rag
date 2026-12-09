"""Check regulation citations in older cases against the text in force on the decision date.

For each 8/20 CFR citation in a pre-2026 case: fetch the section as of the decision date
(eCFR history from 2017, govinfo annual CFR 1996-2016), find the cited paragraph in that old text,
and match it by content to today's paragraphs. Writes the runtime map used by search.
"""

from __future__ import annotations

import json
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
from clean_regulations import parse_section  # noqa: E402

LINKS = ROOT / "data/processed/map/links.jsonl"
CASES = ROOT / "data/processed/cases/cases.jsonl"
LAWS = ROOT / "data/processed/laws/laws.jsonl"
CACHE = ROOT / "data/raw/cfr_history"
OUT_CHECKS = ROOT / "data/processed/map/version_checks.jsonl"
OUT_MAP = ROOT / "data/processed/map/versions.json"

ECFR_START = "2017-01-03"   # first date eCFR history can return
SAME, CHANGED = 0.85, 0.6  # text similarity thresholds
HEADERS = {"User-Agent": "immigration-rag research (mhd-Hammad@users.noreply.github.com)"}


def get(url: str, params: dict | None = None) -> requests.Response:
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=180)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed: {url} {params}")


# --- Old text sources ---
def ecfr_versions(title: int, sec: str) -> list[str]:
    path = CACHE / f"versions_{title}_{sec}.json"
    if not path.exists():
        r = get(f"https://www.ecfr.gov/api/versioner/v1/versions/title-{title}.json", {"section": sec})
        path.write_text(r.text, encoding="utf-8")
        time.sleep(1)
    return sorted({v["date"] for v in json.loads(path.read_text(encoding="utf-8"))["content_versions"]})


def ecfr_xml(title: int, sec: str, date: str) -> str:
    path = CACHE / f"ecfr_{title}_{sec}_{date}.xml"
    if not path.exists():
        r = get(f"https://www.ecfr.gov/api/versioner/v1/full/{max(date, ECFR_START)}/title-{title}.xml", {"section": sec})
        path.write_text(r.content.decode("utf-8"), encoding="utf-8")
        time.sleep(1)
    xml = path.read_text(encoding="utf-8")
    return xml.replace(f'<DIV8 N="{sec}"', f'<DIV8 N="§ {sec}"', 1)


def govinfo_xml(title: int, sec: str, year: int) -> str | None:
    path = CACHE / f"govinfo_{title}_{sec}_{year}.xml"
    if not path.exists():
        part, _, num = sec.partition(".")
        try:
            r = get(f"https://www.govinfo.gov/link/cfr/{title}/{part}", {"sectionnum": num, "year": year, "link-type": "xml"})
        except RuntimeError:
            return None
        if "<SECTION" not in r.text:
            return None
        path.write_text(r.content.decode("utf-8"), encoding="utf-8")
        time.sleep(1)
    x = path.read_text(encoding="utf-8")
    # Reshape the annual-edition XML into the eCFR layout parse_section reads
    x = re.sub(r"<PRTPAGE[^>]*/>", "", x)
    x = re.sub(r'<E T="0[347]">(.*?)</E>', r"<I>\1</I>", x, flags=re.S)
    m = re.search(r"<SECTION>(.*?)</SECTION>", x, re.S)
    if not m:
        return None
    subj = re.search(r"<SUBJECT>(.*?)</SUBJECT>", m.group(1), re.S)
    return f'<DIV8 N="§ {sec}"><HEAD>§ {sec} {subj.group(1) if subj else ""}</HEAD>{m.group(1)}</DIV8>'


def old_version(title: int, sec: str, date: str) -> tuple[str, str, str | None]:
    """(source, version label, xml) for the section text in force on `date`."""
    if date >= ECFR_START:
        vs = [v for v in ecfr_versions(title, sec) if v <= date]
        if vs:
            return "ecfr", vs[-1], ecfr_xml(title, sec, vs[-1])
    year = int(date[:4])
    if title == 20 and date[5:] < "04-01":
        year -= 1  # title 20 is revised as of April 1
    if year < 1996:
        return "none", "", None
    return "govinfo", str(year), govinfo_xml(title, sec, year)


# --- Text comparison ---
def norm(rec: dict) -> list[str]:
    t = rec["text"].split("\n\n", 1)[-1]                     # body only: drop label (has the number) and headings
    t = re.sub(r"\(\s*[0-9A-Za-z]{1,6}\s*\)", " ", t)       # drop paragraph designators
    return re.findall(r"[a-z0-9]+", t.lower())


def similarity(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    seq = SequenceMatcher(None, a[:400], b[:400], autojunk=False).ratio()
    if len(a) > 400 or len(b) > 400:  # long units (e.g. definition lists): order can shift, compare word overlap
        sa, sb = set(a), set(b)
        seq = max(seq, len(sa & sb) / len(sa | sb))
    return seq


def units(recs: dict[str, list[str]]) -> dict[str, list[str]]:
    """Clause + all its sub-clauses, in order, for every level, including levels with no text of their own
    (e.g. 103.2(a)(1) whose text starts at (a)(1)(i))."""
    out: dict[str, list[str]] = {}
    for k, v in recs.items():
        p = k.split(":")
        for i in range(3, len(p) + 1):
            out.setdefault(":".join(p[:i]), []).extend(v)
    return out


def family(a: str, b: str) -> bool:
    return a == b or a.startswith(b + ":") or b.startswith(a + ":")


_SETS: dict[int, dict[str, set]] = {}


def best_match(old: list[str], current: dict[str, list[str]]) -> tuple[str | None, float]:
    sets = _SETS.setdefault(id(current), {k: set(v) for k, v in current.items()})
    s_old = set(old)
    short = sorted(current, key=lambda k: -len(s_old & sets[k]) / (len(s_old | sets[k]) or 1))[:8]
    scored = [(k, similarity(old, current[k])) for k in short]
    return max(scored, key=lambda x: x[1]) if scored else (None, 0.0)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    dates = {}
    for l in CASES.open(encoding="utf-8"):
        s = json.loads(l)
        dates.setdefault(s["case_id"], s["decision_date"])
    in_laws = {json.loads(l)["rule_id"] for l in LAWS.open(encoding="utf-8")}
    links = [json.loads(l) for l in LINKS.open(encoding="utf-8")]
    todo = [l for l in links if l["kind"] == "cfr" and l["rule_id"] and (dates.get(l["case_id"]) or "9999") < "2026"
            and l["rule_id"].split(":")[1] in ("8", "20")]
    print(f"pre-2026 CFR citations to check: {len(todo)}")

    current_xml = {t: (ROOT / f"data/raw/ecfr/ECFR-title{t}.xml").read_text(encoding="utf-8") for t in (8, 20)}
    cur_cache: dict[tuple[int, str], dict[str, list[str]]] = {}
    old_cache: dict[tuple[int, str, str], dict[str, list[str]] | None] = {}
    unit_cache: dict[tuple, dict[str, list[str]]] = {}
    checks = []
    for i, l in enumerate(todo, 1):
        _, t, sec, *_ = l["rule_id"].split(":")
        title, date = int(t), dates[l["case_id"]]
        if (title, sec) not in cur_cache:
            cur_cache[(title, sec)] = {r["rule_id"]: norm(r) for r in parse_section(title, sec, current_xml[title], "2026-01-01", True)} \
                if f'<DIV8 N="§ {sec}"' in current_xml[title] else {}
        current = cur_cache[(title, sec)]
        if (title, sec, "current") not in unit_cache:
            unit_cache[(title, sec, "current")] = units(current)
        source, version, xml = old_version(title, sec, date)
        key = (title, sec, version)
        if key not in old_cache:
            old_cache[key] = {r["rule_id"]: norm(r) for r in parse_section(title, sec, xml, "2026-01-01", True)} if xml else None
            unit_cache[key] = units(old_cache[key]) if old_cache[key] else {}
        old = old_cache[key]
        row = {"case_id": l["case_id"], "section_id": l["section_id"], "cited": l["rule_id"], "label": l["label"],
               "decision_date": date, "source": source, "version": version, "linked_to": l["target"]}
        cited = l["rule_id"]
        if old is None:
            row.update(status="no history" if source == "none" else "fetch failed")
        elif cited not in unit_cache[key]:
            row.update(status="not in old text")
        elif not current:
            row.update(status="section removed")
        else:
            ou, cu = unit_cache[key], unit_cache[(title, sec, "current")]
            current = cu  # compare clause + sub-clauses on both sides
            same = similarity(ou[cited], cu[cited]) if cited in cu else 0.0
            if cited in old and cited in cur_cache[(title, sec)]:
                same = max(same, similarity(old[cited], cur_cache[(title, sec)][cited]))
            best, score = best_match(ou[cited], cu)
            if best and family(best, cited):  # matched its own sub-clause or parent: same rule, now split
                same, best = max(same, score), cited
            if same >= SAME:
                row.update(status="same", current_id=cited, score=round(same, 3))
            elif best and best != cited and score >= SAME and same < CHANGED:  # same number no longer fits
                row.update(status="renumbered", current_id=best, score=round(score, 3), same_id_score=round(same, 3),
                           confidence="high" if score >= 0.9 else "low")
            elif cited in current and same >= CHANGED:
                row.update(status="edited", current_id=cited, score=round(same, 3))
            elif cited in current:
                row.update(status="changed", current_id=cited, score=round(same, 3),
                           best_other=best, best_score=round(score, 3))
            else:
                row.update(status="removed", best_other=best, best_score=round(score, 3))
        row["in_laws"] = row.get("current_id") in in_laws
        checks.append(row)
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}")

    OUT_CHECKS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in checks), encoding="utf-8")

    # Runtime map: today's clause -> old ids that meant it, with date range and cases
    renum: dict[str, dict[str, dict]] = {}
    changed: dict[str, dict] = {}
    for r in checks:
        if r["status"] == "renumbered":
            e = renum.setdefault(r["current_id"], {}).setdefault(r["cited"], {"from": r["decision_date"], "to": r["decision_date"], "case_ids": []})
        elif r["status"] in ("changed", "removed"):
            e = changed.setdefault(r["cited"], {"from": r["decision_date"], "to": r["decision_date"], "case_ids": []})
        else:
            continue
        e["from"], e["to"] = min(e["from"], r["decision_date"]), max(e["to"], r["decision_date"])
        if r["case_id"] not in e["case_ids"]:
            e["case_ids"].append(r["case_id"])
    out = {"renumbered": {k: [{"old_id": o, **v} for o, v in d.items()] for k, d in renum.items()},
           "changed": changed}
    OUT_MAP.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    from collections import Counter
    print("status:", Counter(r["status"] for r in checks).most_common())
    print(f"renumbered clauses: {len(out['renumbered'])} | changed/removed: {len(changed)}")
    print(f"-> {OUT_CHECKS.relative_to(ROOT)}, {OUT_MAP.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

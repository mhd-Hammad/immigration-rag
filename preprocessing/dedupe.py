"""Remove duplicate and excluded documents and write clean manifests."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ingestion"))
from download_courtlistener import AGENCY_RE, CATEGORY_RE, opinion_text  # noqa: E402

RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed/manifests"
REPORT = ROOT / "data/processed/reports/dedupe_report.json"

# Files excluded from the dataset, with the reason. Raw copies stay in data/raw/.
EXCLUDE = {
    "adopted_Matter_of_IT_Ascent_Inc..pdf": "pages 2-4 are images with no text layer (would need OCR)",
}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def name_quality(name: str) -> tuple:
    """Prefer real case names ('Mantena v. Johnson') over docket-like ones ('2476-Cv')."""
    name = name or ""
    return (" v. " in name, not re.match(r"^\d", name), len(name))


report: dict[str, list] = {}

# ---- AAO non-precedent decisions -------------------------------------------------
rows = jsonl(RAW / "aao/pdfs/manifest.jsonl")
seen_url, seen_hash, unique, dups = {}, {}, [], []
for r in rows:
    if r["url"] in seen_url:
        dups.append({"rule": "same record listed twice", "file": r["file"], "kept": seen_url[r["url"]]["file"]})
        continue
    h = file_hash(RAW / "aao/pdfs" / r["file"])
    if h in seen_hash:
        kept = seen_hash[h]
        kept.setdefault("also_filed_under", []).append(r["category"])
        dups.append({"rule": "identical PDF bytes", "file": r["file"], "category": r["category"], "kept": kept["file"]})
        seen_url[r["url"]] = kept
        continue
    r["sha256"] = h
    seen_url[r["url"]] = seen_hash[h] = r
    unique.append(r)
write_jsonl(OUT / "aao.jsonl", unique)
report["aao"] = dups
print(f"AAO non-precedent: {len(rows)} rows -> {len(unique)} unique ({len(dups)} duplicates)")

# ---- Precedent and adopted decisions ----------------------------------------------
rows = jsonl(RAW / "precedents/manifest.jsonl")
seen_url, seen_hash, unique, dups = {}, {}, [], []
excluded = [{"file": r["file"], "name": r["name"], "reason": EXCLUDE[r["file"]]} for r in rows if r["file"] in EXCLUDE]
rows = [r for r in rows if r["file"] not in EXCLUDE]
report["excluded"] = excluded
for r in rows:
    if r["url"] in seen_url:
        dups.append({"rule": "same record listed twice", "name": r["name"], "kept": seen_url[r["url"]]["name"]})
        continue
    h = file_hash(RAW / "precedents/pdfs" / r["file"])
    if h in seen_hash:
        dups.append({"rule": "identical PDF bytes", "name": r["name"], "kept": seen_hash[h]["name"]})
        seen_url[r["url"]] = seen_hash[h]
        continue
    r["sha256"] = h
    seen_url[r["url"]] = seen_hash[h] = r
    unique.append(r)
precedents = unique
write_jsonl(OUT / "precedents.jsonl", precedents)
report["precedents"] = dups
print(f"Precedent/adopted: {len(rows)} rows -> {len(unique)} unique ({len(dups)} duplicates)")

# ---- CourtListener opinions -------------------------------------------------------
rows = jsonl(RAW / "courtlistener/manifest.jsonl")
by_id: dict[int, dict] = {}
id_dups = []
for r in rows:
    if r["opinion_id"] in by_id:
        id_dups.append({"rule": "same record listed twice", "case_name": r["case_name"], "opinion_id": r["opinion_id"]})
        continue
    by_id[r["opinion_id"]] = r

# Recompute relevance from saved text (manifest labels can be stale)
for r in by_id.values():
    data = json.loads((RAW / "courtlistener/opinions" / f"{r['opinion_id']}.json").read_text(encoding="utf-8"))
    text = opinion_text(data)
    r["relevant_categories"] = [c for c in r["categories"] if CATEGORY_RE[c].search(text)]
    r["relevant"] = bool(AGENCY_RE.search(text)) and bool(r["relevant_categories"])
    r["chars"] = len(text)

relevant = [r for r in by_id.values() if r["relevant"]]
dropped_irrelevant = [{"case_name": r["case_name"], "court": r["court"]} for r in by_id.values() if not r["relevant"]]

groups: dict[str, list[dict]] = {}
for r in relevant:
    data = json.loads((RAW / "courtlistener/opinions" / f"{r['opinion_id']}.json").read_text(encoding="utf-8"))
    r["text_sha256"] = text_hash(opinion_text(data))
    groups.setdefault(r["text_sha256"], []).append(r)

unique, text_dups = [], []
for copies in groups.values():
    copies.sort(key=lambda c: name_quality(c["case_name"]), reverse=True)
    keep = copies[0]
    for other in copies[1:]:
        for cat in other["relevant_categories"]:
            if cat not in keep["relevant_categories"]:
                keep["relevant_categories"].append(cat)
        keep.setdefault("duplicate_opinion_ids", []).append(other["opinion_id"])
        text_dups.append({"rule": "identical opinion text", "case_name": other["case_name"],
                          "opinion_id": other["opinion_id"], "kept": keep["case_name"], "kept_id": keep["opinion_id"]})
    unique.append(keep)

# Cross-source: a precedent decision that CourtListener also returned (e.g. Dhanasar).
precedent_names = {re.sub(r"[^a-z]", "", p["name"].lower().replace("matter of", "")) for p in precedents}
cross = []
final = []
for r in unique:
    key = re.sub(r"[^a-z]", "", (r["case_name"] or "").lower().replace("matter of", ""))
    if key and key in precedent_names and "Court" not in (r["court"] or ""):
        cross.append({"rule": "already in precedents", "case_name": r["case_name"], "court": r["court"]})
        continue
    final.append(r)

write_jsonl(OUT / "courtlistener.jsonl", final)
report["courtlistener"] = id_dups + text_dups + cross
report["courtlistener_not_relevant"] = dropped_irrelevant
print(f"CourtListener: {len(rows)} rows -> {len(by_id)} unique ids -> {len(relevant)} relevant "
      f"-> {len(final)} unique texts ({len(id_dups)} repeated rows, {len(text_dups)} same text, "
      f"{len(cross)} already in precedents, {len(dropped_irrelevant)} not relevant)")

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\nDuplicates removed:")
for source in ("aao", "precedents", "courtlistener"):
    for d in report[source]:
        print(f"  [{source}] {d['rule']}: {d.get('file') or d.get('name') or d.get('case_name')}"
              f"{'  -> kept ' + str(d['kept']) if 'kept' in d else ''}")
print("\nNot relevant (excluded):")
for d in dropped_irrelevant:
    print(f"  {d['case_name'][:60]} | {d['court']}")
print(f"\nreport: {REPORT.relative_to(ROOT)}")

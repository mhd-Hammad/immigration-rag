"""Download in-domain AAO decision PDFs from the listing (10 s delay)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

USER_AGENT = "ImmigrationRAG-portfolio-bot/0.1 (educational project)"
DELAY_SECONDS = 10

LISTING = Path("data/raw/aao/listing.jsonl")
PDF_DIR = Path("data/raw/aao/pdfs")
MANIFEST = PDF_DIR / "manifest.jsonl"

# AAO topic title (as shown on the listing) -> our category label.
IN_DOMAIN = {
    "Petition for a Nonimmigrant Worker (Temporary Worker in a Specialty Occupation or Fashion Model – H-1B)": "H-1B",
    "Petition for a Nonimmigrant Worker (Intracompany Transferee – L-1)": "L-1",
    "Petition for a Nonimmigrant Worker (Extraordinary Ability – O)": "O-1",
    "Petition for a Nonimmigrant Worker (Free Trade Agreement / NAFTA Professional – TN)": "TN",
    "Petition for a Nonimmigrant Treaty Investor (E-2)": "E-2",
    "Immigrant Petition for Alien Worker (Extraordinary Ability)": "EB-1A",
    "Immigrant Petition for Alien Worker (Outstanding Professors/Researchers)": "EB-1B",
    "Immigrant Petition for Alien Worker (Multinational Managers/Executives)": "EB-1C",
    "Immigrant Petition for Alien Worker (Advanced Degree, Exceptional Ability, National Interest Waiver)": "EB-2/NIW",
    "Immigrant Petition for Alien Worker (Professionals and Other Workers)": "EB-3",
    "Immigrant Petition for Alien Worker (Skilled Workers filed after 1-6-2010)": "EB-3",
    "Revocation of Approval of Immigrant Visa Petition": "I-140 revocation",
}


def load_listing() -> list[dict]:
    unique = {}
    for line in LISTING.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            unique.setdefault(row["url"], row)  # the listing can contain repeats; keep the first
    rows = list(unique.values())
    for r in rows:
        r["category"] = IN_DOMAIN.get(r["topic_title"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", action="store_true", help="print counts and exit")
    parser.add_argument("--per-category", type=int, default=25)
    parser.add_argument("--year", type=int, default=2026, help="only use decisions from this year")
    parser.add_argument("--caps", default="", help='per-category overrides, e.g. "EB-1A=100,EB-2/NIW=100"')
    args = parser.parse_args()

    rows = load_listing()
    total_listed = len(rows)
    rows = [r for r in rows if (r["decision_date"] or "").startswith(str(args.year))]
    print(f"year filter {args.year}: {len(rows)} of {total_listed} listed decisions")
    in_domain = [r for r in rows if r["category"]]
    counts = Counter(r["category"] for r in in_domain)
    dates = [r["decision_date"] for r in rows if r["decision_date"]]
    print(f"listed: {len(rows)} decisions ({min(dates)} to {max(dates)}), in domain: {len(in_domain)}")
    for cat in sorted(set(IN_DOMAIN.values())):
        print(f"  {cat:<17} {counts.get(cat, 0)}")
    if args.counts:
        return

    caps = {k.strip(): int(v) for k, v in (p.split("=") for p in args.caps.split(",") if p.strip())}
    by_cat = defaultdict(list)
    for r in sorted(in_domain, key=lambda r: r["decision_date"] or "", reverse=True):
        if len(by_cat[r["category"]]) < caps.get(r["category"], args.per_category):
            by_cat[r["category"]].append(r)
    sample = [r for rs in by_cat.values() for r in rs]

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if MANIFEST.exists():
        done = {json.loads(l)["url"] for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in sample if r["url"] not in done]
    print(f"\nsample: {len(sample)}, already downloaded: {len(sample) - len(todo)}, to download: {len(todo)}")

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    for i, r in enumerate(todo, 1):
        try:
            resp = session.get(r["url"], timeout=60)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"[{i}/{len(todo)}] FAILED {r['file']}: {exc}", file=sys.stderr)
            time.sleep(DELAY_SECONDS)
            continue
        body = resp.content
        if not body.startswith(b"%PDF"):
            print(f"[{i}/{len(todo)}] NOT A PDF {r['file']}, skipped", file=sys.stderr)
            time.sleep(DELAY_SECONDS)
            continue
        (PDF_DIR / r["file"]).write_bytes(body)
        record = {**r, "fetched_at": datetime.now(timezone.utc).isoformat(),
                  "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)}
        with MANIFEST.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[{i}/{len(todo)}] ok {r['category']:<10} {r['file']} ({len(body):,} bytes)")
        if i < len(todo):
            time.sleep(DELAY_SECONDS)


if __name__ == "__main__":
    main()

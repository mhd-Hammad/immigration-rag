"""Combine the three cleaned law sources into laws.jsonl."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAWS = ROOT / "data/processed/laws"
SOURCES = ["statute.jsonl", "regulations.jsonl", "policy_manual.jsonl"]  # authority order

records, seen = [], set()
for name in SOURCES:
    for line in (LAWS / name).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["rule_id"] in seen:
            raise SystemExit(f"duplicate rule_id across sources: {r['rule_id']}")
        seen.add(r["rule_id"])
        records.append(r)

(LAWS / "laws.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
print(f"laws.jsonl: {len(records)} records, {sum(len(r['text'].split()) for r in records):,} words")
for src, n in Counter(r["source"] for r in records).items():
    print(f"  {src:<20} {n}")

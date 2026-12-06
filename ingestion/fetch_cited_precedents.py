"""Download precedents cited by at least 5 of our cases."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pymupdf
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "preprocessing"))
sys.path.insert(0, str(ROOT / "ingestion"))
from citations import find_citations, learn_precedent_names  # noqa: E402
from download_courtlistener import opinion_text  # noqa: E402
from download_precedents import EOIR_INDEX, MANIFEST, USER_AGENT, download  # noqa: E402

MIN_DOCS = 5

texts = []
for line in (ROOT / "data/processed/manifests/aao.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    texts.append(" ".join("\n".join(p.get_text() for p in pymupdf.open(ROOT / "data/raw/aao/pdfs" / r["file"])).split()))
for line in (ROOT / "data/processed/manifests/courtlistener.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    texts.append(opinion_text(json.loads((ROOT / f"data/raw/courtlistener/opinions/{r['opinion_id']}.json").read_text(encoding="utf-8"))))
names = learn_precedent_names(texts)
docs = Counter()
for t in texts:
    docs.update({c.rule_id for c in find_citations(t, names) if c.kind == "prec" and c.rule_id})

index = {f"prec:{r['volume']}:{r['page']}": r for r in json.loads(EOIR_INDEX.read_text(encoding="utf-8"))}
have = {f"prec:{r['citation'].split()[0]}:{r['citation'].split()[-1]}"
        for r in (json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip())
        if r.get("kind") == "precedent"}

wanted, not_listed = [], []
for pid, n in docs.most_common():
    if n < MIN_DOCS or pid in have:
        continue
    (wanted if pid in index else not_listed).append((pid, n))

print(f"precedents cited by >= {MIN_DOCS} documents and not yet downloaded: {len(wanted) + len(not_listed)}")
for pid, n in wanted:
    print(f"  {n:>4} docs  {pid:<14} {index[pid]['title'][:70]}")
print(f"not on the EOIR index (BIA/AG decisions or other volumes): {len(not_listed)}")
for pid, n in not_listed[:15]:
    print(f"  {n:>4} docs  {pid}")

parser = argparse.ArgumentParser()
parser.add_argument("--download", action="store_true")
if parser.parse_args().download and wanted:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    items = [{"kind": "precedent", "name": index[p]["title"].split(",")[0].strip(), "citation": index[p]["citation"],
              "year": index[p]["year"], "decided_by": index[p]["decided_by"], "url": index[p]["url"],
              "precedent_status": "precedent", "cited_by_docs": n} for p, n in wanted]
    download(session, items)

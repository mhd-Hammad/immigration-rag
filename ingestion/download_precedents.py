"""Download AAO precedent (justice.gov) and adopted (uscis.gov) decisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

USER_AGENT = "ImmigrationRAG-portfolio-bot/0.1 (educational project)"
DELAY_SECONDS = 10
OUT = Path("data/raw/precedents")
MANIFEST = OUT / "manifest.jsonl"
EOIR_INDEX = OUT / "eoir_index.json"
AAO_PAGE = "https://www.uscis.gov/administrative-appeals/aao-decisions"

# AAO precedents since 2000 that are in the employment-based domain (H-G-G-, a juvenile case, excluded).
EOIR_SELECTED = [
    "25 I&N Dec. 359",  # Al Wazzan
    "25 I&N Dec. 369",  # Chawathe
    "25 I&N Dec. 799",  # Skirball Cultural Center
    "26 I&N Dec. 532",  # Leacheng International
    "26 I&N Dec. 537",  # Christo's
    "26 I&N Dec. 542",  # Simeio Solutions
    "26 I&N Dec. 884",  # Dhanasar
    "29 I&N Dec. 491",  # Texperts
    "30 I&N Dec. 67",   # Borges Borsoi
]


def done_urls() -> set[str]:
    if not MANIFEST.exists():
        return set()
    return {json.loads(l)["url"] for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()}


def download(session: requests.Session, items: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pdfs").mkdir(exist_ok=True)
    done = done_urls()
    todo = [i for i in items if i["url"] not in done]
    print(f"{len(items)} selected, {len(items) - len(todo)} already downloaded, {len(todo)} to download", flush=True)
    for n, item in enumerate(todo, 1):
        try:
            resp = session.get(item["url"], timeout=120)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"[{n}/{len(todo)}] FAILED {item['name']}: {exc}", file=sys.stderr, flush=True)
            time.sleep(DELAY_SECONDS)
            continue
        body = resp.content
        if not body.startswith(b"%PDF"):
            print(f"[{n}/{len(todo)}] NOT A PDF {item['name']} ({resp.headers.get('content-type')}), skipped", flush=True)
            time.sleep(DELAY_SECONDS)
            continue
        file_name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{item['kind']}_{item['name']}")[:120] + ".pdf"
        (OUT / "pdfs" / file_name).write_bytes(body)
        record = {**item, "file": file_name, "bytes": len(body),
                  "sha256": hashlib.sha256(body).hexdigest(),
                  "fetched_at": datetime.now(timezone.utc).isoformat()}
        with MANIFEST.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[{n}/{len(todo)}] ok {item['name']} ({len(body):,} bytes)", flush=True)
        if n < len(todo):
            time.sleep(DELAY_SECONDS)


def eoir_items(extra: list[str]) -> list[dict]:
    index = {r["citation"]: r for r in json.loads(EOIR_INDEX.read_text(encoding="utf-8"))}
    wanted = EOIR_SELECTED + extra
    missing = [c for c in wanted if c not in index]
    if missing:
        print(f"not in EOIR index: {missing}", flush=True)
    return [{"kind": "precedent", "name": index[c]["title"].split(",")[0].strip(),
             "citation": c, "year": index[c]["year"], "decided_by": index[c]["decided_by"],
             "url": index[c]["url"], "precedent_status": "precedent"}
            for c in wanted if c in index]


def adopted_items(session: requests.Session) -> list[dict]:
    soup = BeautifulSoup(session.get(AAO_PAGE, timeout=60).text, "html.parser")
    time.sleep(DELAY_SECONDS)
    items = []
    for a in soup.find_all("a", href=True):
        if not a["href"].lower().endswith(".pdf"):
            continue
        # The link holds only the case name; "Adopted Decision ..." is in the surrounding <li>.
        container = " ".join((a.find_parent(["li", "p"]) or a).get_text(" ").split())
        if "Adopted Decision" not in container:
            continue
        if "superseded" in container.lower() or "overruled" in container.lower():
            continue  # keep only current adopted decisions
        name = " ".join(a.get_text(" ").split())
        items.append({"kind": "adopted", "name": name, "citation": container.replace(" ,", ","),
                      "url": urljoin(AAO_PAGE, a["href"]), "precedent_status": "adopted"})
    print(f"current adopted decisions found: {len(items)}", flush=True)
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["eoir", "adopted"])
    parser.add_argument("--cite", nargs="*", default=[], help="extra EOIR citations to download")
    args = parser.parse_args()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    items = eoir_items(args.cite) if args.source == "eoir" else adopted_items(session)
    download(session, items)


if __name__ == "__main__":
    main()

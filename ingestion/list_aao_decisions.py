"""List AAO non-precedent decisions from the public decision pages."""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://www.uscis.gov"
URL = f"{BASE}/administrative-appeals/aao-decisions/aao-non-precedent-decisions"
USER_AGENT = "ImmigrationRAG-portfolio-bot/0.1 (educational project)"
DELAY_SECONDS = 10

OUT = Path("data/raw/aao/listing.jsonl")
PROGRESS = Path("data/raw/aao/listing_progress.json")

DATE_RE = re.compile(r"^([A-Z]{3})(\d{2})(\d{4})_")


def parse_items(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    items = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not href.lower().endswith(".pdf") or "/err/" not in href:
            continue
        file_name = href.rsplit("/", 1)[-1]
        parent = a.find_parent(["li", "tr", "div", "article"])
        title = " ".join((parent or a).get_text(" ").split())
        title = re.sub(r"\s*-\s*" + re.escape(file_name[:-4]) + r".*$", "", title)
        m = DATE_RE.match(file_name)
        decided = None
        if m:
            decided = datetime.strptime(f"{m.group(1)}{m.group(2)}{m.group(3)}", "%b%d%Y").date().isoformat()
        items.append({
            "url": urljoin(BASE, href),
            "file": file_name,
            "folder": unquote(href.split("/err/")[1].split("/")[0]),
            "topic_title": title,
            "decision_date": decided,
        })
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-year", type=int, default=2026, help="stop when a page is older than this year")
    parser.add_argument("--max-pages", type=int, default=2000)
    args = parser.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    start_page = 0
    if PROGRESS.exists():
        start_page = json.loads(PROGRESS.read_text())["next_page"]
    seen = set()
    if OUT.exists():
        seen = {json.loads(line)["url"] for line in OUT.read_text(encoding="utf-8").splitlines() if line.strip()}

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    old_streak = 0  # the list is not strictly date-ordered, so require several old pages in a row
    for page in range(start_page, args.max_pages):
        resp = None
        for attempt in range(1, 4):
            try:
                resp = session.get(URL, params={"page": page}, timeout=30)
                resp.raise_for_status()
                break
            except requests.RequestException as exc:
                print(f"page {page}: attempt {attempt} failed ({type(exc).__name__}), retrying in 30 s", flush=True)
                resp = None
                time.sleep(30)
        if resp is None:
            print(f"page {page}: FAILED 3 times; stopping, re-run to resume")
            break
        items = parse_items(resp.text)
        if not items:
            print(f"page {page}: no items, end of list")
            break
        new = [i for i in items if i["url"] not in seen]
        with OUT.open("a", encoding="utf-8") as f:
            for item in new:
                f.write(json.dumps(item) + "\n")
                seen.add(item["url"])
        PROGRESS.write_text(json.dumps({"next_page": page + 1}))
        years = [int(i["decision_date"][:4]) for i in items if i["decision_date"]]
        print(f"page {page}: {len(new)} new, dates {min(i['decision_date'] or '' for i in items)}..{max(i['decision_date'] or '' for i in items)}, total {len(seen)}")
        old_streak = old_streak + 1 if years and max(years) < args.min_year else 0
        if old_streak >= 10:
            print(f"page {page}: 10 pages in a row older than {args.min_year}, stopping")
            break
        time.sleep(DELAY_SECONDS)


if __name__ == "__main__":
    main()

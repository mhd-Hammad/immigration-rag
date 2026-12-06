"""List and download USCIS Policy Manual chapters (10 s delay)."""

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

BASE = "https://www.uscis.gov"
TOC_URL = f"{BASE}/policy-manual/table-of-contents"
CRAWL_DELAY_SECONDS = 10  # from robots.txt
USER_AGENT = "ImmigrationRAG-portfolio-bot/0.1 (educational project)"

RAW_DIR = Path("data/raw/policy_manual")
MANIFEST = RAW_DIR / "manifest.jsonl"

CHAPTER_RE = re.compile(r"^/policy-manual/volume-(\d+)-part-([a-z]+)-chapter-(\d+)$")


def get(session: requests.Session, url: str) -> requests.Response:
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    return resp


def discover_chapters(session: requests.Session) -> list[dict]:
    """Parse the table of contents for chapter links. One request."""
    resp = get(session, TOC_URL)
    soup = BeautifulSoup(resp.text, "html.parser")
    found: dict[str, dict] = {}
    for a in soup.find_all("a", href=True):
        path = a["href"].split("#")[0].split("?")[0]
        if path.startswith(BASE):
            path = path[len(BASE):]
        m = CHAPTER_RE.match(path)
        if not m:
            continue
        found[path] = {
            "volume": int(m.group(1)),
            "part": m.group(2).upper(),
            "chapter": int(m.group(3)),
            "title": " ".join(a.get_text(" ").split()),
            "url": urljoin(BASE, path),
        }
    return sorted(found.values(), key=lambda c: (c["volume"], c["part"], c["chapter"]))


def already_fetched() -> set[str]:
    if not MANIFEST.exists():
        return set()
    urls = set()
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            urls.add(json.loads(line)["url"])
    return urls


def fetch_pages(session: requests.Session, urls: list[str]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    done = already_fetched()
    todo = [u for u in urls if u not in done]
    print(f"{len(urls)} requested, {len(urls) - len(todo)} already fetched, {len(todo)} to fetch")
    for i, url in enumerate(todo, 1):
        slug = url.rstrip("/").rsplit("/", 1)[-1]
        try:
            resp = get(session, url)
        except requests.RequestException as exc:
            print(f"[{i}/{len(todo)}] FAILED {url}: {exc}", file=sys.stderr)
            time.sleep(CRAWL_DELAY_SECONDS)
            continue
        body = resp.content
        (RAW_DIR / f"{slug}.html").write_bytes(body)
        record = {
            "url": url,
            "file": f"{slug}.html",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "sha256": hashlib.sha256(body).hexdigest(),
            "status": resp.status_code,
            "bytes": len(body),
        }
        with MANIFEST.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[{i}/{len(todo)}] ok {slug} ({len(body)} bytes)")
        if i < len(todo):
            time.sleep(CRAWL_DELAY_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["list", "fetch"])
    parser.add_argument("--volumes", type=int, nargs="*", default=[2, 6, 7])
    parser.add_argument("--limit", type=int, default=None, help="max pages to fetch")
    parser.add_argument("--urls-file", type=Path, help="text file with one chapter URL per line")
    args = parser.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    if args.command == "list":
        chapters = [c for c in discover_chapters(session) if c["volume"] in args.volumes]
        out = Path("data/raw/policy_manual/chapters_toc.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(chapters, indent=2), encoding="utf-8")
        for c in chapters:
            print(f"V{c['volume']} Part {c['part']} Ch {c['chapter']:>2}  {c['title']}")
        print(f"\n{len(chapters)} chapters written to {out}")
        return

    if args.urls_file:
        urls = [u.strip() for u in args.urls_file.read_text().splitlines() if u.strip()]
    else:
        urls = [c["url"] for c in discover_chapters(session) if c["volume"] in args.volumes]
        time.sleep(CRAWL_DELAY_SECONDS)
    if args.limit:
        urls = urls[: args.limit]
    fetch_pages(session, urls)


if __name__ == "__main__":
    main()

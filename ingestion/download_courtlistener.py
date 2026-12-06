"""Search and download federal court opinions from CourtListener (rate-limited)."""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://www.courtlistener.com/api/rest/v4"
USER_AGENT = "ImmigrationRAG-portfolio-bot/0.1 (educational project)"
DELAY_SECONDS = 75       # 48 requests/hour, under the 50/hour limit
RESERVE = 5              # leave a few daily requests unused
FILED_AFTER = "2015-01-01"

OUT_DIR = Path("data/raw/courtlistener")
CANDIDATES = OUT_DIR / "candidates.jsonl"
SEARCH_DONE = OUT_DIR / "search_done.json"
OPINION_DIR = OUT_DIR / "opinions"
MANIFEST = OUT_DIR / "manifest.jsonl"

AGENCY = r'(USCIS|Citizenship and Immigration Services)'
QUERIES = {
    "H-1B": f'"H-1B" AND "specialty occupation" AND {AGENCY}',
    "L-1": f'("L-1A" OR "L-1B" OR "intracompany transferee") AND {AGENCY}',
    "O-1": f'"O-1" AND "extraordinary ability" AND {AGENCY}',
    "EB-1A": f'"extraordinary ability" AND "I-140" AND {AGENCY}',
    "EB-2/NIW": f'"national interest waiver" AND {AGENCY}',
    "E-2": f'"E-2" AND "treaty investor" AND {AGENCY}',
    "AC21 portability": '("204(j)" OR "AC21") AND portability',
}

# Relevance rules applied to the full opinion text after download.
AGENCY_RE = re.compile(r"\bUSCIS\b|Citizenship and Immigration Services", re.I)
CATEGORY_RE = {
    "H-1B": re.compile(r"H-1B", re.I),
    "L-1": re.compile(r"L-1[AB]?\b|intracompany transferee", re.I),
    "O-1": re.compile(r"\bO-1", re.I),
    "EB-1A": re.compile(r"extraordinary ability", re.I),
    "EB-2/NIW": re.compile(r"national interest waiver", re.I),
    "E-2": re.compile(r"\bE-2\b|treaty investor", re.I),
    "AC21 portability": re.compile(r"204\(j\)|AC21", re.I),
}

FEDERAL_COURT_RE = re.compile(r"^(District Court,|Court of Appeals for the|Supreme Court of the United States)")


TEXT_FIELDS = ["plain_text", "html_with_citations", "html", "html_lawbox", "html_columbia",
               "html_anon_2020", "xml_harvard", "xml_scan"]


def opinion_text(data: dict) -> str:
    """Return the first non-empty text field, with markup removed."""
    for field in TEXT_FIELDS:
        value = data.get(field) or ""
        if value.strip():
            return " ".join(re.sub(r"<[^>]+>", " ", value).split())
    return ""


class QuotaExhausted(Exception):
    pass


class Client:
    def __init__(self, token: str) -> None:
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Token {token}"
        self.session.headers["User-Agent"] = USER_AGENT
        self.daily_left = self._daily_left()
        print(f"daily requests left at start: {self.daily_left}", flush=True)
        self.last_request = 0.0

    def _daily_left(self) -> int:
        data = {}
        for attempt in (1, 2, 3):
            try:
                data = self.session.get(f"{API}/api-usage/", timeout=180).json()
                break
            except requests.RequestException as exc:
                print(f"usage check failed ({type(exc).__name__}), retry {attempt}/3", flush=True)
                time.sleep(30)
        else:
            sys.exit("could not reach CourtListener usage endpoint; try again later")
        rows = [r for r in data.get("current_usage", []) if r["scope"] == "user" and r["rate"].endswith("/day")]
        return rows[0]["remaining"] if rows else 0

    def get(self, url: str, params: dict | None = None) -> dict:
        if self.daily_left <= RESERVE:
            raise QuotaExhausted
        wait = DELAY_SECONDS - (time.time() - self.last_request)
        if wait > 0:
            time.sleep(wait)
        for attempt in (1, 2, 3):
            self.last_request = time.time()
            try:
                resp = self.session.get(url, params=params, timeout=180)
            except requests.RequestException as exc:
                print(f"    request failed ({type(exc).__name__}), retry {attempt}/3", flush=True)
                time.sleep(DELAY_SECONDS)
                continue
            if resp.status_code == 429:
                retry = int(resp.headers.get("Retry-After", "600"))
                print(f"    429 rate limited, waiting {retry} s", flush=True)
                time.sleep(retry)
                continue
            self.daily_left -= 1
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"failed 3 times: {url}")


def load_token() -> str:
    for line in Path(".env").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("COURTLISTENER_TOKEN="):
            return line.split("=", 1)[1].strip()
    sys.exit("COURTLISTENER_TOKEN missing from .env")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def phase_search(client: Client) -> None:
    done = json.loads(SEARCH_DONE.read_text()) if SEARCH_DONE.exists() else {}
    candidates = {c["opinion_id"]: c for c in read_jsonl(CANDIDATES)}
    for category, query in QUERIES.items():
        if done.get(category) == "complete":
            continue
        url, params = f"{API}/search/", {"type": "o", "q": query, "filed_after": FILED_AFTER}
        if isinstance(done.get(category), str) and done[category].startswith("http"):
            url, params = done[category], None  # resume at the saved next-page cursor
        while url:
            data = client.get(url, params)
            kept = skipped = 0
            for r in data.get("results", []):
                court = r.get("court", "")
                if not FEDERAL_COURT_RE.match(court):
                    skipped += 1
                    continue
                for op in r.get("opinions", []):
                    oid = op.get("id")
                    if oid is None:
                        continue
                    if oid in candidates:
                        if category not in candidates[oid]["categories"]:
                            candidates[oid]["categories"].append(category)
                        continue
                    candidates[oid] = {
                        "opinion_id": oid,
                        "cluster_id": r.get("cluster_id"),
                        "case_name": r.get("caseName"),
                        "court": court,
                        "court_id": r.get("court_id"),
                        "date_filed": r.get("dateFiled"),
                        "docket_number": r.get("docketNumber"),
                        "citation": r.get("citation"),
                        "url": "https://www.courtlistener.com" + r.get("absolute_url", ""),
                        "categories": [category],
                    }
                    kept += 1
            print(f"search {category}: +{kept} federal, {skipped} non-federal skipped, total candidates {len(candidates)}", flush=True)
            CANDIDATES.write_text("".join(json.dumps(c) + "\n" for c in candidates.values()), encoding="utf-8")
            url, params = data.get("next"), None
            done[category] = url or "complete"
            SEARCH_DONE.write_text(json.dumps(done, indent=2))


def phase_fetch(client: Client, only: set[str] | None = None) -> None:
    OPINION_DIR.mkdir(parents=True, exist_ok=True)
    fetched = {m["opinion_id"] for m in read_jsonl(MANIFEST)}
    todo = [c for c in read_jsonl(CANDIDATES) if c["opinion_id"] not in fetched]
    if only:
        todo = [c for c in todo if only & set(c["categories"])]
    # Fetch categories with no other case source first (AAO has no AC21 or E-2 decisions).
    priority = ["AC21 portability", "E-2", "O-1", "L-1", "H-1B", "EB-2/NIW", "EB-1A"]
    todo.sort(key=lambda c: min(priority.index(cat) for cat in c["categories"]))
    print(f"fetch: {len(todo)} opinions to download, {len(fetched)} already done", flush=True)
    for i, c in enumerate(todo, 1):
        data = client.get(f"{API}/opinions/{c['opinion_id']}/")
        text = opinion_text(data)
        relevant_to = [cat for cat in c["categories"] if CATEGORY_RE[cat].search(text)]
        is_relevant = bool(AGENCY_RE.search(text)) and bool(relevant_to)
        (OPINION_DIR / f"{c['opinion_id']}.json").write_text(json.dumps(data), encoding="utf-8")
        record = {**c, "relevant": is_relevant, "relevant_categories": relevant_to, "chars": len(text),
                  "fetched_at": datetime.now(timezone.utc).isoformat()}
        with MANIFEST.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        flag = "keep" if is_relevant else "DROP"
        print(f"[{i}/{len(todo)}] {flag} {c['case_name'][:55]} | {c['court'][:30]} | {c['date_filed']} | {len(text):,} chars | left today {client.daily_left}", flush=True)


def main() -> None:
    # Optional category filter, e.g. download_courtlistener.py E-2 O-1
    only = set(sys.argv[1:]) or None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = Client(load_token())
    try:
        phase_search(client)
        phase_fetch(client, only)
        print("all done", flush=True)
    except QuotaExhausted:
        print(f"stopping: daily allowance down to {client.daily_left}. Re-run after it resets to continue.", flush=True)


if __name__ == "__main__":
    main()

"""Download eCFR Title 8 and US Code Title 8 bulk XML."""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import requests

USER_AGENT = "ImmigrationRAG-portfolio-bot/0.1 (educational project)"
DELAY_SECONDS = 10

ECFR_URL = "https://www.govinfo.gov/bulkdata/ECFR/title-8/ECFR-title8.xml"
USC_DOWNLOAD_PAGE = "https://uscode.house.gov/download/download.shtml"


def log(manifest: Path, record: dict) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def save(session: requests.Session, url: str, out: Path, manifest: Path) -> bytes:
    resp = session.get(url, timeout=120)
    resp.raise_for_status()
    body = resp.content
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(body)
    log(manifest, {
        "url": url,
        "file": out.name,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(body).hexdigest(),
        "status": resp.status_code,
        "bytes": len(body),
    })
    print(f"ok {out} ({len(body):,} bytes)")
    return body


def find_usc_title8_zip(session: requests.Session) -> str:
    """Find the current release point's Title 8 XML zip on the download page."""
    for page in (USC_DOWNLOAD_PAGE, "https://uscode.house.gov/download.html"):
        resp = session.get(page, timeout=60)
        if resp.status_code != 200:
            continue
        m = re.search(r'href="([^"]*xml_usc08@[^"]+\.zip)"', resp.text)
        if m:
            return urljoin(page, m.group(1))
    raise RuntimeError("Could not find the Title 8 XML zip link on the US Code download page")


def main() -> None:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    # 1. Regulations (eCFR Title 8)
    ecfr_dir = Path("data/raw/ecfr")
    try:
        save(session, ECFR_URL, ecfr_dir / "ECFR-title8.xml", ecfr_dir / "manifest.jsonl")
    except requests.RequestException as exc:
        print(f"FAILED eCFR download: {exc}", file=sys.stderr)

    time.sleep(DELAY_SECONDS)

    # 2. Statute (US Code Title 8, which contains the INA)
    usc_dir = Path("data/raw/uscode")
    try:
        zip_url = find_usc_title8_zip(session)
        time.sleep(DELAY_SECONDS)
        body = save(session, zip_url, usc_dir / zip_url.rsplit("/", 1)[-1], usc_dir / "manifest.jsonl")
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            zf.extractall(usc_dir)
            print(f"extracted: {zf.namelist()}")
    except (requests.RequestException, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"FAILED US Code download: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()

"""
AlTibbi scraper — orchestrator.

Usage (run on a machine that can reach altibbi.com — NOT inside this
sandboxed dev container, which only allow-lists package-registry domains):

    # Step 1 (do this first): quick sanity probe of ONE page, dumps raw
    # HTML for you to inspect and confirm/fix selectors in parser.py
    python -m scraping.scraper --probe-only --category امراض-الدم

    # Step 2: discover real page/question counts per candidate category
    # (separate script: discover_category_counts.py)

    # Step 3: full scrape of one category with resumability
    python -m scraping.scraper --category امراض-الدم --max-pages 50
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path

import requests

from . import config, pagination, parser

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("altibbi_scraper")


class PoliteSession:
    """Wraps requests with retries, backoff, and enforced delay between calls."""

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(config.REQUEST_HEADERS)

    def get(self, url: str) -> requests.Response | None:
        for attempt in range(1, config.MAX_RETRIES + 1):
            try:
                resp = self.session.get(url, timeout=config.REQUEST_TIMEOUT_SECONDS)
                if resp.status_code == 200:
                    return resp
                if resp.status_code == 404:
                    logger.warning("404 Not Found: %s", url)
                    return None
                logger.warning(
                    "Non-200 status %s on attempt %d/%d for %s",
                    resp.status_code, attempt, config.MAX_RETRIES, url,
                )
            except requests.RequestException as exc:
                logger.warning(
                    "Request error on attempt %d/%d for %s: %s",
                    attempt, config.MAX_RETRIES, url, exc,
                )

            if attempt < config.MAX_RETRIES:
                sleep_s = config.BACKOFF_FACTOR ** attempt
                time.sleep(sleep_s)

        logger.error("Giving up on %s after %d attempts", url, config.MAX_RETRIES)
        return None

    def polite_sleep(self) -> None:
        time.sleep(random.uniform(config.MIN_DELAY_SECONDS, config.MAX_DELAY_SECONDS))


class Checkpoint:
    """Tracks which (category, page) have already been fetched so a run can
    be safely stopped and resumed without re-fetching or duplicating data."""

    def __init__(self, category_slug: str) -> None:
        self.path = config.CHECKPOINT_DIR / f"{category_slug}.json"
        self.state = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {"completed_pages": [], "collected_question_urls": []}

    def save(self) -> None:
        self.path.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def is_page_done(self, page: int) -> bool:
        return page in self.state["completed_pages"]

    def mark_page_done(self, page: int, question_urls: list[str]) -> None:
        self.state["completed_pages"].append(page)
        self.state["collected_question_urls"].extend(question_urls)
        self.save()


def probe_one_page(category_slug: str) -> None:
    """Fetch a single page, dump raw HTML, print what parser.py extracted.
    Run this FIRST before any real scraping — see module docstring."""
    session = PoliteSession()
    url = pagination.category_url(category_slug, page=1)
    logger.info("Probing %s", url)

    resp = session.get(url)
    if resp is None:
        logger.error("Probe failed — could not fetch %s", url)
        return

    debug_path = config.DATA_DEBUG_DIR / f"{category_slug}_page1.html"
    debug_path.write_text(resp.text, encoding="utf-8")
    logger.info("Raw HTML saved to %s — inspect this if extraction looks wrong", debug_path)

    previews = parser.parse_category_listing(resp.text, config.BASE_URL)
    logger.info("Extracted %d question previews from page 1", len(previews))
    for p in previews[:5]:
        print(f"  - {p.title}  ->  {p.url}")

    last_page = parser.find_last_page_number(resp.text)
    logger.info("Detected last page number: %s", last_page if last_page else "unknown (no paginator found)")


def scrape_category(category_slug: str, max_pages: int | None = None) -> list[dict]:
    """
    Scrape a category's question previews page by page (title + URL only —
    full question+answer detail fetching is a separate pass, kept distinct
    so a partial run still yields a usable listing dataset).

    Resumable: pages already recorded in the checkpoint file are skipped.
    """
    session = PoliteSession()
    checkpoint = Checkpoint(category_slug)
    all_records: list[dict] = []

    page = 1
    empty_pages_in_a_row = 0

    while True:
        if max_pages and page > max_pages:
            logger.info("Reached max_pages=%d limit, stopping.", max_pages)
            break

        if checkpoint.is_page_done(page):
            logger.info("Page %d already done (checkpoint), skipping fetch.", page)
            page += 1
            continue

        url = pagination.category_url(category_slug, page)
        resp = session.get(url)
        session.polite_sleep()

        if resp is None:
            logger.warning("Failed to fetch page %d, stopping category scrape.", page)
            break

        previews = parser.parse_category_listing(resp.text, config.BASE_URL)

        if not previews:
            empty_pages_in_a_row += 1
            logger.info("Page %d returned 0 items (%d consecutive empty).", page, empty_pages_in_a_row)
            if empty_pages_in_a_row >= 2:
                logger.info("Two consecutive empty pages — assuming end of category.")
                break
        else:
            empty_pages_in_a_row = 0
            for p in previews:
                all_records.append({"category": category_slug, "title": p.title, "url": p.url})

        checkpoint.mark_page_done(page, [p.url for p in previews])
        page += 1

    logger.info("Finished category=%s — collected %d question previews", category_slug, len(all_records))
    return all_records


def main() -> None:
    ap = argparse.ArgumentParser(description="AlTibbi category scraper")
    ap.add_argument("--category", required=True, help="Category slug, e.g. امراض-الدم")
    ap.add_argument("--probe-only", action="store_true", help="Fetch 1 page, dump HTML, exit")
    ap.add_argument("--max-pages", type=int, default=None)
    args = ap.parse_args()

    if args.probe_only:
        probe_one_page(args.category)
        return

    records = scrape_category(args.category, max_pages=args.max_pages)
    out_path = config.DATA_RAW_DIR / f"{args.category}_listing.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info("Wrote %d records to %s", len(records), out_path)


if __name__ == "__main__":
    main()

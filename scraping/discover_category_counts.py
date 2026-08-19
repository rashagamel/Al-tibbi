"""
Phase 1/2 discovery script.

Purpose: BEFORE committing to a final set of 10-20 categories, measure how
much data each CANDIDATE category actually has. This directly answers
your open question ("let me decide after seeing per-category counts").

For each candidate category, this fetches ONLY page 1 (cheap, respectful),
tries to detect the last paginator page number, and estimates total
question count = last_page * items_on_page_1. Categories where the slug is
wrong (404) or no paginator is found are flagged for manual follow-up
rather than silently skipped.

Run:
    python -m scraping.discover_category_counts

Output:
    data/raw/category_counts.csv
"""

from __future__ import annotations

import csv
import logging

from . import config, pagination, parser
from .scraper import PoliteSession

logger = logging.getLogger("altibbi_scraper.discover")


def discover() -> list[dict]:
    session = PoliteSession()
    rows: list[dict] = []

    for cat in config.CANDIDATE_CATEGORIES:
        url = pagination.category_url(cat.slug, page=1)
        resp = session.get(url)
        session.polite_sleep()

        if resp is None:
            rows.append({
                "slug": cat.slug, "label_ar": cat.label_ar, "label_en": cat.label_en,
                "status": "FETCH_FAILED_CHECK_SLUG", "last_page": None,
                "items_page1": None, "estimated_total": None,
            })
            continue

        previews = parser.parse_category_listing(resp.text, config.BASE_URL)
        last_page = parser.find_last_page_number(resp.text)

        estimated_total = None
        if last_page and previews:
            estimated_total = last_page * len(previews)

        status = "OK"
        if not previews:
            status = "ZERO_ITEMS_CHECK_SELECTORS_OR_SLUG"
        elif not last_page:
            status = "NO_PAGINATOR_FOUND_SINGLE_PAGE_OR_CHECK_MARKUP"

        rows.append({
            "slug": cat.slug, "label_ar": cat.label_ar, "label_en": cat.label_en,
            "status": status, "last_page": last_page,
            "items_page1": len(previews), "estimated_total": estimated_total,
        })
        logger.info("%-30s status=%s last_page=%s items_p1=%s est_total=%s",
                    cat.label_en, status, last_page, len(previews), estimated_total)

    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    rows = discover()
    out_path = config.DATA_RAW_DIR / "category_counts.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote category count report to %s", out_path)
    logger.info("Sort/inspect this CSV by estimated_total to pick your final category set.")


if __name__ == "__main__":
    main()

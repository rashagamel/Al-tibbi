"""
HTML parsing for AlTibbi category and question-detail pages.

Design principle: DO NOT trust a single hard-coded selector. The old
assignment's code assumed `class="question-item-container"` and
`itemprop="acceptedAnswer"`. We don't know if that's still accurate, so
every extraction function tries several strategies in order and logs which
one worked (or that all failed), instead of silently returning garbage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

logger = logging.getLogger("altibbi_scraper.parser")


@dataclass
class QuestionPreview:
    """A question as it appears in a category listing page (not full detail)."""
    title: str
    url: str


@dataclass
class QuestionDetail:
    """Full extracted content from a question detail page."""
    question: str
    answer: str | None
    doctor: str | None
    date: str | None
    extraction_method: str  # which fallback strategy succeeded, for auditing


def _first_nonempty_text(tag: Tag | None) -> str | None:
    if tag is None:
        return None
    text = tag.get_text(strip=True)
    return text or None


def parse_category_listing(html: str, base_url: str) -> list[QuestionPreview]:
    """
    Extract question preview items (title + link) from a category page.

    Strategy order:
      1. Schema.org microdata: itemtype="...Question" / itemprop="name"
      2. Legacy class name from the old assignment: "question-item-container"
      3. Generic fallback: any <a> whose href contains the category path
         segment and whose text looks like a question (ends with '?' or
         Arabic question mark '؟', or is reasonably long).
    """
    soup = BeautifulSoup(html, "html.parser")
    results: list[QuestionPreview] = []

    # Strategy 1: schema.org Question microdata
    for item in soup.find_all(attrs={"itemtype": lambda v: v and "Question" in v}):
        name_tag = item.find(attrs={"itemprop": "name"})
        link_tag = item.find("a", href=True)
        title = _first_nonempty_text(name_tag) or _first_nonempty_text(item.find("h2"))
        if title and link_tag:
            results.append(QuestionPreview(title=title, url=link_tag["href"]))

    if results:
        logger.info("parse_category_listing: schema.org strategy found %d items", len(results))
        return results

    # Strategy 2: legacy class name
    for item in soup.find_all("div", class_="question-item-container"):
        h2 = item.find("h2")
        link_tag = item.find("a", href=True)
        title = _first_nonempty_text(h2)
        if title and link_tag:
            results.append(QuestionPreview(title=title, url=link_tag["href"]))

    if results:
        logger.info("parse_category_listing: legacy-class strategy found %d items", len(results))
        return results

    # Strategy 3: generic heuristic fallback
    for a in soup.find_all("a", href=True):
        text = a.get_text(strip=True)
        if not text or len(text) < 8:
            continue
        if text.endswith("؟") or text.endswith("?") or len(text) > 25:
            if "اسئلة-طبية" in a["href"] or "/اسئلة-طبية" in a["href"]:
                results.append(QuestionPreview(title=text, url=a["href"]))

    logger.info("parse_category_listing: heuristic strategy found %d items", len(results))
    return results


def parse_question_detail(html: str) -> QuestionDetail | None:
    """
    Extract question text + accepted answer from a question detail page.

    Strategy order mirrors parse_category_listing: schema.org microdata
    first (most sites implementing Q&A rich snippets use
    itemprop="acceptedAnswer" / itemprop="text"), then legacy class guesses,
    then a generic largest-text-block heuristic as a last resort (flagged
    as low-confidence via extraction_method so it can be filtered later).
    """
    soup = BeautifulSoup(html, "html.parser")

    # Strategy 1: schema.org microdata (matches the itemprop the ORIGINAL
    # assignment code already relied on for the answer — most likely to
    # still be present since it's SEO-driven markup, less likely to change
    # than plain CSS classes)
    q_tag = soup.find(attrs={"itemprop": "name"}) or soup.find("h1")
    answer_container = soup.find(attrs={"itemprop": "acceptedAnswer"})
    if q_tag and answer_container:
        answer_text_tag = answer_container.find(attrs={"itemprop": "text"}) or answer_container
        question = _first_nonempty_text(q_tag)
        answer = _first_nonempty_text(answer_text_tag)
        if question and answer:
            return QuestionDetail(
                question=question,
                answer=answer,
                doctor=_first_nonempty_text(soup.find(attrs={"itemprop": "author"})),
                date=_first_nonempty_text(soup.find(attrs={"itemprop": "datePublished"})),
                extraction_method="schema_microdata",
            )

    # Strategy 2: legacy-style class-based guess
    h1 = soup.find("h1")
    answer_div = soup.find("div", class_=lambda c: c and "answer" in c.lower())
    if h1 and answer_div:
        question = _first_nonempty_text(h1)
        answer = _first_nonempty_text(answer_div)
        if question and answer:
            return QuestionDetail(
                question=question,
                answer=answer,
                doctor=None,
                date=None,
                extraction_method="class_heuristic",
            )

    logger.warning("parse_question_detail: all extraction strategies failed")
    return None


def find_last_page_number(html: str) -> int | None:
    """
    Try to find the highest page number linked from a paginator on a
    category listing page. Returns None if no paginator is found (caller
    should then fall back to sequential probing until an empty page).
    """
    soup = BeautifulSoup(html, "html.parser")
    page_numbers: list[int] = []

    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "page=" in href:
            try:
                num = int(href.split("page=")[-1].split("&")[0])
                page_numbers.append(num)
            except ValueError:
                continue

    return max(page_numbers) if page_numbers else None

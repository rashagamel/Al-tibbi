"""
Pagination utilities for AlTibbi category pages.
"""

from __future__ import annotations

from urllib.parse import quote

from . import config


def category_url(slug: str, page: int = 1) -> str:
    """
    Build a category listing URL. Page 1 has no query string (matches the
    live pattern observed: .../اسئلة-طبية/امراض-الدم and
    .../اسئلة-طبية/امراض-الدم?page=2).
    """
    path = f"{config.QUESTIONS_HUB_PATH}/{slug}"
    url = config.BASE_URL + quote(path, safe="/")
    if page > 1:
        url += f"?page={page}"
    return url

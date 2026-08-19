"""Tests for scraping/parser.py — uses small hand-built HTML fixtures, NOT
live requests to altibbi.com (this environment can't reach it anyway, and
tests shouldn't depend on network/live site structure)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scraping.parser import parse_category_listing, parse_question_detail, find_last_page_number

SCHEMA_LISTING_HTML = """
<html><body>
<div itemtype="https://schema.org/Question">
  <h2 itemprop="name">ما أسباب تساقط الشعر؟</h2>
  <a href="/اسئلة-طبية/الامراض-الجلدية/q-123">رابط</a>
</div>
<div itemtype="https://schema.org/Question">
  <h2 itemprop="name">ما علاج الصداع؟</h2>
  <a href="/اسئلة-طبية/الامراض-الجلدية/q-456">رابط</a>
</div>
</body></html>
"""

LEGACY_LISTING_HTML = """
<html><body>
<div class="question-item-container">
  <h2>ما سبب الحمى؟</h2>
  <a href="/اسئلة-طبية/امراض-الاطفال/q-789">رابط</a>
</div>
</body></html>
"""

EMPTY_LISTING_HTML = "<html><body><p>لا توجد نتائج</p></body></html>"

SCHEMA_DETAIL_HTML = """
<html><body>
<h1 itemprop="name">ما أسباب تساقط الشعر؟</h1>
<div itemprop="acceptedAnswer">
  <div itemprop="text">قد يكون بسبب نقص الحديد أو اضطراب هرموني.</div>
</div>
<span itemprop="author">د. فلان</span>
</body></html>
"""

MALFORMED_DETAIL_HTML = "<html><body><p>صفحة غير مكتملة</p></body></html>"

PAGINATOR_HTML = """
<html><body>
<a href="?page=1">1</a><a href="?page=2">2</a><a href="?page=15">15</a>
</body></html>
"""


def test_parse_category_listing_schema_strategy():
    results = parse_category_listing(SCHEMA_LISTING_HTML, "https://altibbi.com")
    assert len(results) == 2
    assert results[0].title == "ما أسباب تساقط الشعر؟"
    assert "q-123" in results[0].url


def test_parse_category_listing_legacy_strategy():
    results = parse_category_listing(LEGACY_LISTING_HTML, "https://altibbi.com")
    assert len(results) == 1
    assert results[0].title == "ما سبب الحمى؟"


def test_parse_category_listing_empty_page():
    results = parse_category_listing(EMPTY_LISTING_HTML, "https://altibbi.com")
    assert results == []


def test_parse_question_detail_schema_strategy():
    detail = parse_question_detail(SCHEMA_DETAIL_HTML)
    assert detail is not None
    assert detail.extraction_method == "schema_microdata"
    assert "تساقط" in detail.question
    assert "الحديد" in detail.answer
    assert detail.doctor == "د. فلان"


def test_parse_question_detail_malformed_returns_none():
    detail = parse_question_detail(MALFORMED_DETAIL_HTML)
    assert detail is None


def test_find_last_page_number():
    assert find_last_page_number(PAGINATOR_HTML) == 15


def test_find_last_page_number_no_paginator():
    assert find_last_page_number(EMPTY_LISTING_HTML) is None

"""
Central configuration for the AlTibbi scraper.

IMPORTANT — read before running:
---------------------------------
This project's assistant (Claude) verified the URL structure, robots.txt,
and category list of altibbi.com by fetching live pages, but could only see
*rendered/markdown-extracted* content, not raw HTML source. That means the
exact CSS class names used in parser.py are BEST-EFFORT / defensive guesses,
not confirmed selectors. The first thing you should do when you run this
on your own machine is:

    python -m scraping.scraper --probe-only --category امراض-الدم

...which fetches ONE page, saves the raw HTML to data/raw/_debug/, and
prints what it managed to extract. If extraction looks wrong, open that
HTML file, find the real class/itemprop names, and adjust SELECTORS below.
"""

from dataclasses import dataclass, field
from pathlib import Path

BASE_URL = "https://altibbi.com"
QUESTIONS_HUB_PATH = "/اسئلة-طبية"

# Identify ourselves honestly. Do not spoof a browser UA to evade detection;
# this is a research/academic scraper and should say so.
USER_AGENT = (
    "AltibbiResearchScraper/0.1 "
    "(Academic NLP project; contact: <put-your-email-here>)"
)

REQUEST_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept-Language": "ar,en;q=0.8",
}

# --- Rate limiting / politeness -------------------------------------------
# robots.txt sets no explicit Crawl-delay for User-agent: *, so we choose a
# conservative one ourselves rather than hammering the site.
MIN_DELAY_SECONDS = 2.5
MAX_DELAY_SECONDS = 5.0
REQUEST_TIMEOUT_SECONDS = 15
MAX_RETRIES = 3
BACKOFF_FACTOR = 2.0  # exponential backoff between retries

# --- Paths -------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DEBUG_DIR = DATA_RAW_DIR / "_debug"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "raw" / "_checkpoints"

for _d in (DATA_RAW_DIR, DATA_DEBUG_DIR, CHECKPOINT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Categories -----------------------------------------------------------
# Slugs confirmed to exist on the live sidebar as of the Phase 1 inspection.
# This list intentionally excludes non-disease taxonomy entries observed on
# the site (e.g. general "biology/chemistry/history of medicine" tags) —
# those are not medical-specialty classes and would pollute the label set.
#
# This is a CANDIDATE list. Use discover_category_counts.py to measure real
# question volume per category before picking your final 10-20 classes —
# do not assume all of these have enough data.

@dataclass(frozen=True)
class Category:
    slug: str          # URL path segment, Arabic, url-unencoded
    label_ar: str       # human-readable Arabic label
    label_en: str       # working English gloss for reporting/plots


CANDIDATE_CATEGORIES: list[Category] = [
    Category("امراض-الدم", "أمراض الدم", "Hematology"),
    Category("مرض-السكري", "مرض السكري", "Diabetes/Endocrinology"),
    Category("امراض-الغدد-الصماء", "أمراض الغدد الصماء", "Endocrinology"),
    Category("امراض-الجهاز-التنفسي", "أمراض الجهاز التنفسي", "Respiratory"),
    Category("ارتفاع-ضغط-الدم", "ارتفاع ضغط الدم", "Hypertension/Cardiology"),
    Category("امراض-القلب-والشرايين", "أمراض القلب والشرايين", "Cardiology"),
    Category("جراحة-العظام", "جراحة العظام", "Orthopedics"),
    Category("الاورام-الخبيثة-والحميدة", "الأورام الخبيثة والحميدة", "Oncology"),
    Category("الامراض-الجلدية", "الأمراض الجلدية", "Dermatology"),
    Category("الامراض-الجنسية", "الأمراض الجنسية", "STDs/Urology"),
    Category("العقم", "العقم", "Fertility/Gynecology"),
    Category("ارجية-حساسية", "أرجية (حساسية)", "Allergy/Immunology"),
    Category("امراض-الاطفال", "أمراض الأطفال", "Pediatrics"),
    Category("امراض-نفسية", "أمراض نفسية", "Psychiatry"),
    Category("الامراض-العصبية", "الأمراض العصبية", "Neurology"),
    Category("انف-اذن-وحنجرة", "أنف أذن وحنجرة", "ENT"),
    Category("الحمل-والولادة", "الحمل والولادة", "Pregnancy/Obstetrics"),
    Category("امراض-المسالك-البولية-والتناسلية", "أمراض المسالك البولية والتناسلية", "Urology"),
    Category("امراض-العيون", "أمراض العيون", "Ophthalmology"),
    Category("امراض-الجهاز-الهضمي", "أمراض الجهاز الهضمي", "Gastroenterology"),
    Category("الامراض-المعدية", "الأمراض المعدية", "Infectious Diseases"),
    Category("امراض-الاسنان", "أمراض الأسنان", "Dentistry"),
    Category("امراض-نسائية", "أمراض نسائية", "Gynecology"),
]

# NOTE: slugs above are transliterated by hand from the sidebar labels using
# the site's own hyphenation convention (spaces -> hyphens, taa marbuta kept,
# alef-hamza forms normalized to bare alef, matching what we observed for
# "امراض-الدم"). A few of these slugs are inferred by pattern, not
# individually fetched and confirmed. discover_category_counts.py will tell
# you immediately (via HTTP status / zero results) which ones are wrong so
# you can fix them — do not trust this list blindly.

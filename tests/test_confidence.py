"""Tests for src/confidence.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.confidence import apply_confidence_gate, is_probably_out_of_domain, PLACEHOLDER_CONFIDENCE_THRESHOLD


def test_high_confidence_passes_through():
    result = apply_confidence_gate("Dermatology", 0.9)
    assert result["prediction"] == "Dermatology"
    assert result["gated"] is False


def test_low_confidence_gets_gated():
    result = apply_confidence_gate("Dermatology", 0.1)
    assert result["prediction"] == "Uncertain / Needs Review"
    assert result["gated"] is True


def test_threshold_boundary():
    just_below = apply_confidence_gate("X", PLACEHOLDER_CONFIDENCE_THRESHOLD - 0.01)
    just_above = apply_confidence_gate("X", PLACEHOLDER_CONFIDENCE_THRESHOLD + 0.01)
    assert just_below["gated"] is True
    assert just_above["gated"] is False


def test_out_of_domain_detects_obvious_non_medical():
    assert is_probably_out_of_domain("ما هي عاصمة فرنسا؟") is True
    assert is_probably_out_of_domain("what's the weather today") is True


def test_out_of_domain_allows_medical_question():
    assert is_probably_out_of_domain("ما أسباب تساقط الشعر؟") is False

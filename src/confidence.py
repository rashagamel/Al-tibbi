"""
Confidence thresholding + basic out-of-domain heuristics.

The threshold below (0.35) is a PLACEHOLDER chosen to make the demo's
tiny synthetic model produce visible "Uncertain" results — it was NOT
derived from real validation data (there isn't any real validation data
yet). Once you have a real trained model, re-derive this threshold by
scanning validation-set confidence values and picking the point that
best trades off coverage vs. accuracy on held-out examples — do not
reuse 0.35 blindly.
"""

from __future__ import annotations

PLACEHOLDER_CONFIDENCE_THRESHOLD = 0.35

# Extremely lightweight non-medical keyword guard, meant only to catch the
# most obvious out-of-domain inputs (e.g. "what is the capital of France")
# for the demo. This is NOT a robust domain classifier — a proper solution
# would train a binary in-domain/out-of-domain head or use the retrieval
# similarity score itself (very low max similarity to any known medical
# question is itself a signal) rather than a keyword list.
_OBVIOUS_NON_MEDICAL_HINTS = ["عاصمة", "كرة القدم", "capital", "football", "طقس", "weather"]


def is_probably_out_of_domain(text: str) -> bool:
    lowered = text.lower()
    return any(hint in lowered for hint in _OBVIOUS_NON_MEDICAL_HINTS)


def apply_confidence_gate(prediction: str, confidence: float) -> dict:
    if is_probably_out_of_domain(prediction):
        pass  # placeholder — kept explicit rather than silently no-op'd
    if confidence < PLACEHOLDER_CONFIDENCE_THRESHOLD:
        return {"prediction": "Uncertain / Needs Review", "confidence": confidence, "gated": True}
    return {"prediction": prediction, "confidence": confidence, "gated": False}

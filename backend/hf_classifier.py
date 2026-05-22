"""
Zero-shot email classifier using facebook/bart-large-mnli via HuggingFace transformers.

Model is downloaded once (~1.6 GB) to the local HF cache and reused.
Inference on CPU takes ~1-3 seconds per email — only called for ambiguous
cases that the deterministic rules couldn't resolve.
"""

from __future__ import annotations

import re
from functools import lru_cache

# ---------------------------------------------------------------------------
# Candidate labels — phrased as hypotheses the NLI model evaluates against
# the email text (premise). More specific = better discrimination.
# ---------------------------------------------------------------------------

_LABELS = [
    "This email rejects the job application: the company will not move forward, "
    "the position is filled, or the candidate was not selected.",

    "This email keeps the job application active: it confirms receipt, "
    "schedules an interview, requests an assessment or documents, "
    "or says the application is under review.",

    "This email extends a formal job offer: it includes an offer letter, "
    "compensation details, a start date, or asks the candidate to sign.",

    "This email is a job alert, newsletter, or automated job recommendation "
    "and is not a direct response to a specific application.",
]

_STATUS_FOR_LABEL = [
    "REJECTED",
    "WAITING",
    "OFFERED",
    "NOT_JOB_APPLICATION",
]


@lru_cache(maxsize=1)
def _pipeline():
    """Load the zero-shot pipeline once and cache it for the process lifetime."""
    from transformers import pipeline as hf_pipeline
    print("[hf_classifier] Loading facebook/bart-large-mnli … (first run only)")
    return hf_pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        device=-1,          # CPU; change to 0 for CUDA if available
    )


def classify(subject: str, sender: str, body: str) -> dict:
    """
    Run zero-shot NLI classification.

    Returns a dict with:
        status          – REJECTED | WAITING | OFFERED | NOT_JOB_APPLICATION | NEEDS_REVIEW
        confidence      – float 0-1
        evidence_quote  – empty string (NLI doesn't pinpoint a quote)
        reason          – short explanation
        needs_human_review – bool
    """
    # Trim to what the model can handle without truncation issues
    text = f"Subject: {subject}\nFrom: {sender}\n\n{body[:1200]}"
    # Strip excess whitespace / HTML remnants
    text = re.sub(r"\s{3,}", "\n", text).strip()

    try:
        pipe  = _pipeline()
        result = pipe(text, candidate_labels=_LABELS, multi_label=False)

        top_label = result["labels"][0]
        top_score = float(result["scores"][0])

        # Map back to status
        idx    = _LABELS.index(top_label)
        status = _STATUS_FOR_LABEL[idx]

        # If the model is unsure, return NEEDS_REVIEW instead of a weak guess
        if top_score < 0.55:
            status = "NEEDS_REVIEW"

        return {
            "status":           status,
            "confidence":       round(top_score, 3),
            "evidence_quote":   "",
            "reason":           f"HuggingFace bart-large-mnli zero-shot (score={top_score:.2f})",
            "company":          None,
            "role":             None,
            "needs_human_review": top_score < 0.70,
        }

    except Exception as exc:
        return {
            "status":           "NEEDS_REVIEW",
            "confidence":       0.0,
            "evidence_quote":   "",
            "reason":           f"HF classifier error: {exc}",
            "company":          None,
            "role":             None,
            "needs_human_review": True,
        }

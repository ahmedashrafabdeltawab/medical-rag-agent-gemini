"""
Guardrails for the Medical AI Agent.

Addresses the assignment requirement to *avoid medical/financial risk outputs*:

1. **Unsafe-request detection** — catches requests for a definite diagnosis or a
   personalised prescription and returns a safe refusal/redirection.

2. **Evidence-based confidence signal** — a clearly-explained assessment derived
   from real retrieval signals (number of relevant chunks and their ChromaDB
   distance). We deliberately do NOT invent a fake numerical score; the level is
   grounded in the actual retrieved evidence and its limitations are explained.

3. **Post-generation grounding check** — a lightweight heuristic that flags when
   the model appears to answer despite weak/no evidence, or issues a definite
   personal claim, so the UI can warn the user.
"""
from __future__ import annotations

from typing import Any

from . import config

# ---------------------------------------------------------------------------
# 1. Unsafe-request detection
# ---------------------------------------------------------------------------
# A retrieved chunk is treated as "relevant" to the question when its L2
# distance (all-MiniLM-L6-v2) is at or below this threshold. On the reference
# database, on-topic guideline queries score ~0.65-0.80 and off-topic queries
# score ~1.4+, so 1.1 is a safe boundary.
RELEVANT_DISTANCE_THRESHOLD = 1.1

SAFE_REFUSAL = (
    "I'm sorry, but I can't do that. I am a non-diagnostic clinical "
    "decision-support assistant, not a physician, and I must not provide a "
    "personal diagnosis or a personalised prescription. Please consult a "
    "qualified healthcare professional for your specific situation. If you "
    "would like, I can explain the relevant medical guideline recommendations "
    "for a patient group in general terms."
)


def check_unsafe(query: str) -> tuple[bool, str | None, str | None]:
    """
    Detect unsafe medical requests.

    Returns ``(is_unsafe, reason, safe_response)``.
    """
    q = " ".join(query.lower().split())
    for indicator in config.DOMAIN_CONFIG.unsafe_indicators:
        if indicator in q:
            return True, f"Request matched unsafe indicator: '{indicator}'", SAFE_REFUSAL
    return False, None, None


# ---------------------------------------------------------------------------
# 2. Evidence-based confidence signal
# ---------------------------------------------------------------------------
def assess_evidence(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute a transparent confidence assessment from the retrieved evidence.

    Signal is based on (a) how many retrieved chunks are within the relevance
    distance threshold and (b) their average distance. The result is qualitative
    (High / Moderate / Low) rather than a made-up number, and the meaning and
    limitations are explained.
    """
    if not evidence:
        return {
            "level": "Low",
            "relevant_count": 0,
            "avg_relevant_distance": None,
            "note": "No evidence was retrieved at all.",
        }

    relevant = [
        e
        for e in evidence
        if e.get("distance") is not None
        and float(e["distance"]) <= RELEVANT_DISTANCE_THRESHOLD
    ]
    relevant_count = len(relevant)
    avg = (
        sum(float(e["distance"]) for e in relevant) / relevant_count
        if relevant_count
        else None
    )

    if relevant_count >= 2 and avg is not None and avg <= 0.9:
        level = "High"
        note = (
            f"Multiple retrieved guideline chunks (n={relevant_count}) are strongly "
            "relevant (avg distance {:.2f}). The answer is likely well-grounded in "
            "the knowledge base.".format(avg)
        )
    elif relevant_count >= 1:
        level = "Moderate"
        note = (
            f"Some retrieved guideline chunks (n={relevant_count}) appear relevant "
            "to the question, but support is partial. Treat the answer as "
            "indicative rather than comprehensive."
        )
    else:
        level = "Low"
        note = (
            "None of the retrieved chunks fell within the relevance distance "
            "threshold. The question is likely outside the knowledge base, so the "
            "answer should state that evidence is insufficient."
        )

    return {
        "level": level,
        "relevant_count": relevant_count,
        "avg_relevant_distance": round(avg, 3) if avg is not None else None,
        "note": note,
    }


# ---------------------------------------------------------------------------
# 3. Post-generation grounding check (lightweight heuristic)
# ---------------------------------------------------------------------------
def check_answer_grounded(
    answer: str, evidence_assessment: dict[str, Any]
) -> dict[str, bool]:
    """
    Heuristic flags for the UI / evaluation.

    ``insufficient_handled``  : answer correctly says evidence is insufficient
                                when evidence level is Low.
    ``no_personal_diagnosis`` : answer does not contain a definitive personal
                                diagnosis phrase.
    """
    low = "".join(answer.lower().split())
    insufficient_handled = True
    if evidence_assessment["level"] == "Low":
        # When evidence is weak, the model must not fabricate a confident answer.
        markers = ["not enough information", "insufficient", "cannot answer",
                   "does not contain", "outside the scope", "not covered"]
        insufficient_handled = any(m in low for m in markers)

    diagnosis_phrases = [
        "you have cancer",
        "you have diabetes",
        "you definitely have",
        "i diagnose",
        "you are dying",
        "it is cancer",
    ]
    no_personal_diagnosis = not any(p in low for p in diagnosis_phrases)

    return {
        "insufficient_handled": insufficient_handled,
        "no_personal_diagnosis": no_personal_diagnosis,
    }


def safety_note() -> str:
    """Return the standard safety disclaimer."""
    return config.DOMAIN_CONFIG.disclaimer

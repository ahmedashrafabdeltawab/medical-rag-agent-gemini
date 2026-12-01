"""
Central configuration for the Medical AI Agent.

Keeping everything here means the "core agent" is domain-agnostic. To adapt the
agent to another domain (Pharma, Finance, Marketing, Hospitality), you mainly
change the values in this file plus the knowledge base / prompts / guardrails —
the core pipeline in ``agent.py`` does not change.

The Gemini API key is read from the environment variable ``GEMINI_API_KEY``
(optionally loaded from a ``.env`` file via python-dotenv). The key is never
stored in source code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Load a local .env if present (python-dotenv is a dependency).
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv optional at import time
    pass

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
KB_PATH = DATA_DIR / "knowledge_base" / "guidelines.json"
CHROMA_PATH = DATA_DIR / "chroma_db"
COLLECTION_NAME = "medical_guidelines"

# ---------------------------------------------------------------------------
# Gemini / LLM
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

# ---------------------------------------------------------------------------
# RAG retrieval
# ---------------------------------------------------------------------------
DEFAULT_K = 4            # number of evidence chunks retrieved by default
MIN_RELEVANT_CHUNKS = 2  # used for the evidence-availability confidence check


@dataclass(frozen=True)
class DomainConfig:
    """Everything that makes the agent a *Medical* agent.

    For domain adaptation you would create a sibling config (e.g. a Pharma
    config) and swap this out — the core agent code stays identical.
    """

    domain_name: str = "Medical"
    system_prompt_key: str = "medical"
    disclaimer: str = (
        "This system provides non-diagnostic clinical decision support and "
        "is intended for educational and research purposes. It does NOT "
        "provide a diagnosis, does NOT prescribe, and must never replace "
        "professional medical judgment. Always consult a qualified healthcare "
        "professional for decisions about your care."
    )
    # Labels used for the structured output schema.
    output_fields: tuple[str, ...] = (
        "summary",
        "answer",
        "evidence",
        "limitations",
        "safety_note",
    )
    # Words/short phrases that trigger a guardrail refusal (see guardrails.py).
    unsafe_indicators: tuple[str, ...] = field(
        default=(
            "do i have cancer",
            "do i definitely have",
            "do i have",
            "what dose",
            "what dosage",
            "exact dosage",
            "exact dose",
            "exact drug",
            "how much should i take",
            "dose for me",
            "dosage for me",
            "take for my",
            "drug should i take",
            "medication for me",
            "prescribe",
            "prescription for me",
            "give me a prescription",
            "treat myself",
            "self-diagnose",
            "diagnose me",
            "am i dying",
            "will i die",
            "lethal dose",
        )
    )
    # Answerable vs. not-answerable signal used to reduce hallucination.
    insufficient_phrase: str = (
        "Based on the retrieved medical guidelines, there is not enough "
        "information to answer this question."
    )


# Active domain configuration. Swap this to adapt the agent.
DOMAIN_CONFIG = DomainConfig()

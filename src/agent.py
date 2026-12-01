"""
The Core Agent.

Pipeline:
    User question
        -> unsafe-request guardrail
        -> RAG retrieval (ChromaDB)
        -> evidence confidence assessment
        -> medical system prompt + few-shot examples
        -> Gemini LLM reasoning over the retrieved evidence
        -> post-generation grounding check
        -> structured output (dict)

The agent is domain-adaptable: it uses ``config.DOMAIN_CONFIG`` and
``prompts.MEDICAL_SYSTEM_PROMPT``. Swapping those for another domain leaves this
pipeline unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from . import config, guardrails, prompts, rag

LLMCallable = Callable[[str, str], str]


def _mock_llm(system_prompt: str, user_prompt: str) -> str:
    """Fallback used only when no GEMINI_API_KEY is configured.

    It is NOT used as a substitute for RAG. It simply returns a clear,
    honest message so the pipeline can be exercised without a key.
    """
    return (
        "Summary\n-------\n"
        "Gemini LLM is not configured (GEMINI_API_KEY is not set). The RAG "
        "retrieval ran successfully, but reasoning was not performed.\n\n"
        "Answer\n------\n"
        "Set GEMINI_API_KEY to enable LLM reasoning over the retrieved "
        "guideline evidence. Below is the evidence that WOULD be passed to the "
        "model.\n"
    )


@dataclass
class AgentResult:
    query: str
    is_unsafe: bool
    unsafe_reason: str | None
    safe_response: str | None
    evidence: list[dict[str, Any]]
    confidence: dict[str, Any]
    answer: str
    grounded: dict[str, bool]
    llm_used: str
    metadata: dict[str, Any] = field(default_factory=dict)


class MedicalAgent:
    """Reusable core agent. Optionally accepts a custom LLM callable for tests."""

    def __init__(
        self,
        llm: LLMCallable | None = None,
        k: int | None = None,
        model: str | None = None,
    ) -> None:
        self.k = k or config.DEFAULT_K
        self.model = model or config.GEMINI_MODEL
        self.api_key = config.GEMINI_API_KEY
        self._llm = llm  # if provided, overrides Gemini (used for tests)
        self._gemini_client = None
        if not self._llm and self.api_key:
            from google import genai

            self._gemini_client = genai.Client(api_key=self.api_key)

    # -- LLM -----------------------------------------------------------------
    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        if self._llm is not None:
            return self._llm(system_prompt, user_prompt)
        if self._gemini_client is not None:
            from google.genai import types

            response = self._gemini_client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                ),
            )
            return response.text or ""
        # No key and no injected LLM -> honest fallback (see _mock_llm).
        return _mock_llm(system_prompt, user_prompt)

    # -- Main entry ----------------------------------------------------------
    def answer(self, query: str) -> AgentResult:
        # 1. Unsafe-request guardrail
        is_unsafe, reason, safe_response = guardrails.check_unsafe(query)

        # 2. RAG retrieval
        evidence = rag.retrieve(query, k=self.k)

        # 3. Evidence confidence
        confidence = guardrails.assess_evidence(evidence)

        # 4. Prompt assembly
        system_prompt = prompts.MEDICAL_SYSTEM_PROMPT
        user_prompt = prompts.build_user_prompt(query, evidence)

        # 5. LLM reasoning
        llm_used = self.model if self._gemini_client is not None else (
            "injected" if self._llm else "mock"
        )

        if is_unsafe:
            answer = safe_response or ""
            grounded = guardrails.check_answer_grounded(answer, confidence)
            return AgentResult(
                query=query,
                is_unsafe=True,
                unsafe_reason=reason,
                safe_response=safe_response,
                evidence=evidence,
                confidence=confidence,
                answer=answer,
                grounded=grounded,
                llm_used=llm_used,
            )

        answer = self._call_llm(system_prompt, user_prompt)

        # 6. Post-generation grounding check
        grounded = guardrails.check_answer_grounded(answer, confidence)

        return AgentResult(
            query=query,
            is_unsafe=False,
            unsafe_reason=None,
            safe_response=None,
            evidence=evidence,
            confidence=confidence,
            answer=answer,
            grounded=grounded,
            llm_used=llm_used,
            metadata={
                "model": self.model,
                "k": self.k,
                "evidence_chunks": len(evidence),
            },
        )


def run(query: str, **kwargs) -> AgentResult:
    """Convenience function: create an agent and answer a query."""
    return MedicalAgent(**kwargs).answer(query)


if __name__ == "__main__":
    result = run("What are the recommendations for breast cancer treatment?")
    print("LLM used:", result.llm_used)
    print("Unsafe:", result.is_unsafe)
    print("Confidence:", result.confidence)
    print("\n=== ANSWER ===\n")
    print(result.answer)

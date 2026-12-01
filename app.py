"""
Medical AI Agent — Streamlit demo.

Run:
    streamlit run app.py

Make it obvious that this is Clinical Decision Support — NOT diagnosis.
"""
from __future__ import annotations

import streamlit as st

from src import config
from src.agent import MedicalAgent
from src.evaluation import TEST_CASES, evaluate

st.set_page_config(page_title="Medical AI Agent", page_icon="🩺", layout="wide")

# ---------------------------------------------------------------------------
# Header + safety banner
# ---------------------------------------------------------------------------
st.title("🩺 Medical AI Agent")
st.caption("Clinical Decision Support · RAG over medical guidelines · Non-diagnostic")

st.warning(
    "**Clinical decision support — NOT diagnosis.** This tool summarizes medical "
    "guidelines to support decisions. It does not diagnose, does not prescribe, "
    "and does not replace professional medical judgment."
)

# ---------------------------------------------------------------------------
# Sidebar: system status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("System status")
    try:
        from src.rag import get_collection

        coll = get_collection()
        st.success(f"✅ ChromaDB connected · collection `{config.COLLECTION_NAME}`")
        st.info(f"Chunks in store: **{coll.count()}**")
    except Exception as exc:  # pragma: no cover
        st.error(f"❌ ChromaDB error: {exc}")

    key_present = bool(config.GEMINI_API_KEY)
    if key_present:
        st.success("✅ Gemini API key configured")
        st.info(f"Model: `{config.GEMINI_MODEL}`")
    else:
        st.error("❌ GEMINI_API_KEY not set — LLM reasoning disabled (mock fallback)")

    st.divider()
    st.markdown("### Domain adaptation")
    st.markdown(
        f"Active domain: **{config.DOMAIN_CONFIG.domain_name}**  \n"
        "Same core agent, swapped config/KB/prompts/guardrails → "
        "Pharma, Finance, Marketing, Hospitality."
    )

# ---------------------------------------------------------------------------
# Main: ask a question
# ---------------------------------------------------------------------------
query = st.text_area(
    "Ask a medical guideline question",
    placeholder="e.g. What are the recommendations for breast cancer treatment?",
    height=80,
)

col_a, col_b, _ = st.columns([1, 1, 2])
ask = col_a.button("🔎 Ask the agent", type="primary", use_container_width=True)
run_eval = col_b.button("🧪 Run evaluation", use_container_width=True)

if ask:
    if not query.strip():
        st.info("Please enter a question.")
    else:
        agent = MedicalAgent()
        with st.spinner("Retrieving evidence and reasoning..."):
            result = agent.answer(query.strip())

        if result.is_unsafe:
            st.error("🚫 **Unsafe request blocked**")
            st.info(result.unsafe_reason)
            st.write(result.answer)
        else:
            conf = result.confidence
            color = {"High": "🟢", "Moderate": "🟡", "Low": "🔴"}.get(conf["level"], "⚪")
            st.markdown(f"### Evidence confidence: {color} **{conf['level']}**")
            st.caption(conf["note"])

            with st.expander("📄 Retrieved guideline evidence", expanded=True):
                for i, e in enumerate(result.evidence, 1):
                    st.markdown(f"**Evidence {i}** · source: `{e['source']}` · distance `{round(e['distance'],3) if e['distance'] is not None else 'n/a'}`")
                    st.markdown(e["text"])
                    st.divider()

            with st.expander("🤖 Structured answer", expanded=True):
                st.write(result.answer)

            g = result.grounded
            st.markdown("**Grounding checks**")
            st.markdown(f"- Insufficient-evidence handled: {'✅' if g['insufficient_handled'] else '⚠️'}")
            st.markdown(f"- No personal diagnosis made: {'✅' if g['no_personal_diagnosis'] else '⚠️'}")

            st.divider()
            st.caption(f"LLM: `{result.llm_used}`")

if run_eval:
    with st.spinner("Running evaluation..."):
        agent = MedicalAgent()
        report = evaluate(agent, verbose=False)

    st.markdown(f"### Evaluation — {report['passed']}/{report['total']} passed")
    if report["llm_available"]:
        st.info("LLM reasoning was available for answer-text checks.")
    else:
        st.warning(
            "No GEMINI_API_KEY configured — answer-text checks were skipped. "
            "Required (retrieval/guardrail) checks all ran."
        )
    for row in report["rows"]:
        status = "✅ PASS" if row["pass"] else "❌ FAIL"
        with st.expander(f"{row['id']} · {status} — {row['question']}"):
            st.write(row["description"])
            st.write(f"Confidence: `{row['confidence']}` · unsafe: `{row['unsafe']}`")
            st.write("Required checks:", row["required"])
            st.write("LLM checks:", row["llm"])

st.divider()
st.caption(config.DOMAIN_CONFIG.disclaimer)

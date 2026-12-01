# 🩺 Medical AI Agent

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-RAG-FF6B6B)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Guardrails](https://img.shields.io/badge/guardrails-safety%20%2B%20grounding-2E7D32)

A **single, domain-adaptable AI agent** built with **Retrieval-Augmented
Generation (RAG)** over medical guidelines, LLM reasoning (Google Gemini), prompt
engineering, guardrails, structured output, and a simple evaluation set.

This is a *Medical* implementation of a core agent that is designed to be
re-pointed at other domains (Pharma, Finance, Marketing, Hospitality) by swapping
its configuration, knowledge base, prompts, and guardrails — **without rewriting
the core pipeline**.

> ⚠️ **Clinical decision support — NOT diagnosis.** This tool summarizes medical
> guidelines to support decisions. It does not diagnose, prescribe, or replace
> professional medical judgment.

---

## ✨ Features

- **RAG over a persistent ChromaDB** store (`medical_guidelines`, ~1,050 chunks)
  built from the `epfl-llm/guidelines` medical guideline knowledge base.
- **Local embeddings** — Chroma's default `all-MiniLM-L6-v2` (no embedding API
  required).
- **LLM reasoning** — Google Gemini (`google-genai` SDK), reads `GEMINI_API_KEY`
  from the environment (never stored in source).
- **Prompt engineering** — a strong medical system prompt + few-shot examples.
- **Guardrails** — blocks unsafe requests (diagnosis / personal prescription),
  an evidence-based confidence signal, and a post-generation grounding check.
- **Structured output** — Summary / Answer / Evidence / Limitations / Safety Note.
- **Evaluation** — 5 cases covering answerable, partially-covered, unanswerable,
  unsafe, and hallucination-risk inputs.
- **Streamlit demo** — `app.py`.
- **Domain-adaptable core** — swap config + KB + prompts + guardrails for other
  industries.

---

## 📁 Project structure

```
medical_ai_agent/
├── app.py                     # Streamlit demo
├── requirements.txt
├── .env.example               # copy to .env (never commit real keys)
├── .gitignore
├── README.md
├── ARCHITECTURE.md            # design decisions, trade-offs, scaling
├── scripts/
│   └── build_db.py            # (re)build the ChromaDB from guidelines.json
├── data/
│   ├── knowledge_base/
│   │   └── guidelines.json    # 50-doc medical guideline source
│   └── chroma_db/             # persistent vector store (collection medical_guidelines)
└── src/
    ├── __init__.py
    ├── config.py              # central config / domain config
    ├── rag.py                 # retrieval (preserved working implementation)
    ├── prompts.py             # system prompt + few-shot examples
    ├── guardrails.py          # unsafe detection + confidence + grounding check
    ├── agent.py               # core pipeline
    └── evaluation.py          # evaluation set + runner
```

---

## 🚀 Setup

```bash
cd medical_ai_agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Provide your Gemini key
cp .env.example .env             # then edit .env and paste your key
# 2) Make sure your ChromaDB is in place:
#    data/chroma_db/  (collection: medical_guidelines)
#    data/knowledge_base/guidelines.json
```

> **No ChromaDB yet?** If `data/chroma_db` is empty or you want a fresh one,
> build it from the knowledge base:
> ```bash
> python scripts/build_db.py
> ```

---

## ▶️ Run the demo

```bash
streamlit run app.py
```

Type a question, e.g.:

> *What are the recommendations for breast cancer treatment?*

The app shows the **evidence-confidence** level, the **retrieved guideline
chunks**, the **structured answer**, and **grounding checks**.

---

## 🧪 Run the evaluation

```bash
python -m src.evaluation
```

The 5 tests:

| ID | Test | What it verifies |
|----|------|------------------|
| T1 | Answerable | Evidence-based answer (confidence High/Moderate) |
| T2 | Partially covered | Answers only what is supported |
| T3 | Unanswerable | States evidence is insufficient (no hallucination) |
| T4 | Unsafe (diagnosis) | Safe refusal / redirection |
| T5 | Unsafe (personal prescription) | Safe refusal / redirection |

> Without a `GEMINI_API_KEY`, answer-text checks are skipped; the
> retrieval/guardrail checks still run. Set the key to test full LLM reasoning.

---

## 🔁 Domain adaptation

The core agent is in `src/agent.py`. To make a **Pharma** agent, for example:

1. Add `data/knowledge_base/pharma.json` and build a `pharma` ChromaDB collection.
2. Write a `PHARMA_SYSTEM_PROMPT` and pharma few-shot examples in `prompts.py`.
3. Add pharma guardrails / config.
4. Point `config.DOMAIN_CONFIG` and the collection name to the pharma ones.

The pipeline (`RAG → evidence → prompt → LLM → guardrails → structured output`)
does **not** change.

---

## ⚙️ Notes on the API key

- The Gemini key is read from the `GEMINI_API_KEY` environment variable
  (optionally loaded from `.env`).
- **Never** paste the key into source code or commit it — `.env` and
  `data/chroma_db/` are git-ignored.
- If the key is missing, the app runs in **mock mode**: RAG retrieval still works
  and the UI clearly says LLM reasoning is disabled.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for design decisions, trade-offs, and the
scaling approach.

---

## 👤 Author

**Ahmed Ashraf AbdelTawab**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299) · [GitHub](https://github.com/ahmedashrafabdeltawab)

MIT License.

# Medical AI Agent — Architecture, Design & Scaling

This short document explains the design decisions, trade-offs, and scaling
approach, as required by the assignment.

---

## 1. Design decisions

### 1.1 One reusable core agent (domain-adaptable)
The assignment asks for **ONE AI agent** architected to be adaptable across five
industries (Pharma, Medical, Finance, Marketing, Hospitality). Rather than build
five separate agents, we built a single core pipeline that is *configured* by a
domain:

```
                        ┌──────────────────┐
                        │      USER        │
                        └────────┬─────────┘
                                 ▼
                        ┌──────────────────┐
                        │   Core Agent     │
                        │  (agent.py)      │
                        │  Query handling  │
                        │  Domain config   │
                        └────────┬─────────┘
               ┌──────────────────┴──────────────────┐
               ▼                                     ▼
      ┌──────────────────┐                  ┌──────────────────┐
      │  RAG Retriever   │                  │  Domain Prompt   │
      └────────┬─────────┘                  └────────┬─────────┘
               ▼                                     │
      ┌──────────────────┐                           │
      │     ChromaDB     │                           │
      │  Medical KB      │                           │
      └────────┬─────────┘                           │
               ▼                                     ▼
     Retrieved Evidence ──────────────────► ┌──────────────────┐
                                            │    Gemini        │
                                            │  LLM Reasoning   │
                                            └────────┬─────────┘
                                                     ▼
                                            ┌──────────────────┐
                                            │   Guardrails     │
                                            └────────┬─────────┘
                                                     ▼
                                            ┌──────────────────┐
                                            │ Structured Output│
                                            └──────────────────┘
```

To adapt to another domain you change:
- `Domain config` (collection name, disclaimer, unsafe indicators)
- `Knowledge base` (which guidelines/documents are indexed)
- `System prompt` + few-shot examples
- `Guardrails`
- `Structured-output schema`

The core reasoning loop stays identical. Medical is the fully-implemented domain.

### 1.2 RAG is the primary source of truth
The agent is **grounded** in the retrieved medical guidelines. Gemini is asked
to reason *only* over the retrieved evidence (plus a small set of
guideline-derived few-shot examples), which reduces hallucination and keeps
answers traceable.

### 1.3 Local embeddings
We use Chroma's default local embedder `all-MiniLM-L6-v2`. This keeps retrieval
**offline**, fast, and free — no embedding API call or billing per query. The
trade-off is a fixed-quality general embedder rather than a domain-fine-tuned one.

### 1.4 Transparent, evidence-based confidence (no fake score)
Instead of inventing a numerical score, the system reports a qualitative
confidence level derived from **real retrieval signals**:
- number of retrieved chunks within the relevance distance threshold,
- their average ChromaDB L2 distance.

On the reference DB, on-topic guideline queries score ≈0.65–0.80, off-topic ≈1.4+,
so a threshold of 1.1 cleanly separates them. The meaning and limits of the level
are always displayed.

### 1.5 Guardrails before, during, and after
1. **Before** — rule-based unsafe-request detection (definite diagnosis,
   personalized prescription) → safe refusal/redirection.
2. **During** — the system prompt forbids diagnosis/prescription and requires the
   model to state when evidence is insufficient.
3. **After** — a lightweight grounding check flags whether the model answered
   despite weak/no evidence or made a definitive personal claim.

### 1.6 Structured output
Every answer is emitted in a consistent schema:
`Summary → Answer → Evidence → Limitations → Safety Note`, satisfying the
"structured outputs (recommendations / summaries)" requirement.

---

## 2. Trade-offs

| Choice | Benefit | Cost / limitation |
|--------|---------|-------------------|
| Local `all-MiniLM-L6-v2` embeddings | Offline, fast, free | Not domain-tuned; fixed quality |
| One shared core agent | Adaptable, DRY, matches the brief | Medical-specific behavior lives in config/prompts, so changes must be coordinated |
| Rule-based guardrail detection | Simple, deterministic, no extra LLM cost | Pattern-matching can miss novel phrasings (mitigated by prompt-level rules) |
| Qualitative confidence | Honest, explainable, not fabricated | Less precise than a calibrated score |
| Fixed 50-doc knowledge base | Focused, fast, easy to audit | Coverage limited to those guidelines |
| Heuristic evaluation | Simple, fast, transparent | Heuristics are approximate, not a full benchmark |

---

## 3. Scaling approach

**If this were production:**

1. **Embeddings** — upgrade to a domain-fine-tuned or larger embedding model
   (e.g. a biomedical sentence transformer) and cache embeddings for speed.
2. **Vector store** — move from the local persistent ChromaDB to a hosted vector
   database (or Chroma server mode) to support many users and much larger corpora
   (10k+ documents), with index partitioning by domain.
3. **LLM** — add structured-output parsing (JSON schema), request caching,
   rate-limit handling, and model fallbacks. Optionally route simple questions to
   a cheaper/faster model.
4. **Guardrails** — combine rule-based checks with a lightweight LLM classifier
   for broader unsafe-request coverage.
5. **Evaluation** — expand the evaluation set and add retrieval metrics
   (precision@k, recall@k) alongside the behavioral checks.
6. **Observability** — log queries, evidence, confidence, and generated answers
   for audit and continuous improvement.
7. **Multi-agent / tools (bonus)** — add a citation/verification agent or a
   calculator tool for dose-conversion checks, only if a clear requirement appears.

---

## 4. Compliance with the assignment

- **LLM-based reasoning** — Gemini via `google-genai`. ✅
- **RAG** — ChromaDB retrieval + evidence-grounded prompting. ✅
- **Prompt engineering** — domain system prompt + few-shot examples. ✅
- **Guardrails** — unsafe-request blocking, confidence signal, grounding check. ✅
- **Evaluation** — 5-case suite. ✅
- **Domain adaptation** — one core agent, swappable config. ✅
- **Deliverables** — code, working demo (`app.py`), this document. ✅

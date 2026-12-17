# ⚖️ Agentic Legal Contract & Lease Reviewer

A multi-agent AI system that reviews legal contracts and lease agreements, extracts key clauses, scores risks (1–5), suggests balanced redlines, and answers questions with grounded page-level citations.

## Architecture
- **Supervisor Router (LangGraph):** `openai/gpt-oss-20b` routes user queries to 4 specialized agents.
- **Agents (`openai/gpt-oss-120b`):**
  1. **Clause Extraction:** Verbatim clause extraction into validated Pydantic schemas.
  2. **Risk Triage:** 1–5 risk scoring with plain-English explanations.
  3. **Redline Suggestion:** Balanced replacement wording and negotiation notes.
  4. **Grounded RAG Q&A:** Retrieves top-4 chunks from per-contract FAISS index with `[Page X]` citations.
- **Ingestion:** `pdfplumber` with `pytesseract` OCR fallback for scanned PDFs.
- **Vector Store:** Per-contract `FAISS` indexes using local `FastEmbed` (`BAAI/bge-small-en-v1.5`) to prevent cross-document leakage.
- **Backend & UI:** `FastAPI` + `SQLite` + `Streamlit` + `Dockerfile`.

## Evaluation
Tested against a lease agreement containing 7 planted high-risk clauses (`lock-in`, `7 days` unilateral termination, `indemnify` unlimited liability, `without prior notice` entry, `1,000 per day` penalty, `non-refundable` fee, and `auto-renewal`):
- **Red-Flag Recall:** 7/7 (100.0%) *(after normalizing Unicode non-breaking hyphens in eval)*
- **Latency:** 4.09s end-to-end

## Run Locally
1. Create `.env` with `GROQ_API_KEY=your_key`.
2. Install dependencies: `pip install -r requirements.txt`
3. Start backend: `uvicorn app.main:app --reload`
4. Start frontend: `streamlit run frontend/streamlit_app.py`

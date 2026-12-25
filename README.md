# AI-Powered FinTech Customer Support System

A policy-grounded Retrieval-Augmented Generation (RAG) customer support platform built for **FinBase** financial products. It answers customer queries across Personal Loans, Credit Cards, Digital Savings Accounts, Fixed Deposits, UPI Settlements, and KYC Compliance with strict zero-hallucination guardrails and exact page-level citations.

---

## System Architecture

```text
User Query (Text / Browser Voice)
               │
               ▼
   Multi-Hop Query Decomposition
               │
       ┌───────┴───────┐
       ▼               ▼
 FAISS Vector     BM25 Keyword
(all-MiniLM-L6)   Exact Search
       └───────┬───────┘
               ▼
Cross-Encoder Reranker (ms-marco-MiniLM)
               │
               ▼
Grounded LLM Generation + Citation Filter
```

---

## Engineering Decisions & Trade-offs

- **Document Ingestion & Layout-Aware OCR (`PyMuPDF` + `RapidOCR`):** Extracts digital text directly from PDFs, DOCX, and TXT files, with an automatic coordinate-sorted OCR fallback for scanned pages and fee tables. Also normalizes corrupted currency glyphs (`■` -> `₹`) during ingestion.
- **Chunking (`RecursiveCharacterTextSplitter`):** Configured at `chunk_size=1200` with `chunk_overlap=200`. Every chunk is prefixed with `Document Name | Page X` metadata so multi-page policy clauses remain traceable after retrieval.
- **Hybrid Search + Cross-Encoder Reranking:** Dense embeddings (`all-MiniLM-L6-v2`) capture semantic intent, while sparse `BM25Okapi` catches exact FinTech identifiers (e.g., error codes like `U69`, CIBIL thresholds, fee slabs). Top candidates are re-scored via `cross-encoder/ms-marco-MiniLM-L-6-v2` before context assembly.
- **Multi-Hop Query Decomposition:** Compound customer queries are split into up to 3 focused sub-queries so cross-document questions retrieve complete context without truncation.
- **Hallucination Mitigation:** Enforces a strict context-only system prompt with explicit refusal (`"I could not find this information in the provided FinBase knowledge base."`) for out-of-scope queries and validates cited sources against retrieved candidates.
- **Role-Based Access Control (RBAC):** Separates regular customer querying (with hands-free Web Speech voice input) from Admin Mode for uploading, re-indexing, and deleting policy documents.

---

## Evaluation Benchmarks (`eval.py`)

Benchmarked across **10 test queries** spanning all 6 FinBase policy manuals, covering single-hop lookups, multi-condition fee rules, explicit service exclusions, and out-of-domain refusal checks:

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **Answer Accuracy & Guardrail Rate** | **10 / 10 (100.0%)** | Verified exact figures, percentages, and out-of-scope refusals |
| **Citation Grounding Rate** | **10 / 10 (100.0%)** | 100% source attribution for all in-domain answers |
| **Average Query Latency** | **3.67s / query** | End-to-end decomposition, hybrid retrieval, reranking & generation |

Run the evaluation suite:
```bash
python eval.py
```

---

## Project Structure

```text
├── backend/
│   └── rag_engine.py       # Hybrid FAISS + BM25 + Cross-Encoder + OCR pipeline
├── Data/                   # FinBase financial policy manuals (PDFs)
├── vector_store/           # Persisted FAISS index and chunk metadata
├── streamlit_app.py        # Responsive web UI with Admin RBAC & voice input
├── eval.py                 # Automated 10-query accuracy & grounding benchmark
└── requirements.txt        # Python dependencies
```

---

## Local Setup

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd ARTH_FinTech_Support_RAG
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set API key**
   Create a `.env` file in the project root:
   ```env
   GROQ_API_KEY=gsk_xyz...
   ```

4. **Start the app**
   ```bash
   streamlit run streamlit_app.py
   ```

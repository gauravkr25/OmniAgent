# OmniAgent Architecture

## System Overview

OmniAgent is an autonomous multi-agent knowledge synthesis system built on a FastAPI + LangGraph backend, ChromaDB vector store, SQLAlchemy database layer (PostgreSQL / SQLite), and Next.js + TypeScript frontend.

## Multi-Agent LangGraph Workflow

```
User Query
  ├── [autonomous / combined] ──▶ Research Discovery Agent (arXiv, Semantic Scholar, Crossref)
  │                                      │
  └── [documents] ───────────────────────▼
                                Document Analysis Agent (PyMuPDF + pdfplumber + semantic chunking)
                                         │
                                         ▼
                                Knowledge Retrieval Agent (ChromaDB user-isolated semantic search)
                                         │
                                         ▼
                                Critical Analysis Agent (Cross-paper comparison, conflicts, gaps)
                                         │
                                         ▼
                                Synthesis Agent ◀──[retry if verification fails]──┐
                                         │                                        │
                                         ▼                                        │
                                Verification Agent ───────────────────────────────┘
                                         │ [verified / max retries]
                                         ▼
                                Report Generation Agent (Markdown + ReportLab PDF)
```

## Security & Isolation

- **Prompt Injection Defense**: All retrieved paper and PDF excerpts are wrapped in `<untrusted_source>` tags with explicit system instructions treating them strictly as data.
- **User Document Isolation**: Uploaded PDFs are stored per-user and indexed in ChromaDB with `user_id` metadata; retrieval queries filter by `user_id == current_user.id` and verify DB ownership.
- **Auth & Rate Limiting**: Passwords hashed with `bcrypt`, stateless JWTs with revocation table (`revoked_tokens`), and sliding-window rate limiters on auth and API routes.

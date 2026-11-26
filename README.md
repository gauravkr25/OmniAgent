# OmniAgent — Autonomous Multi-Agent Knowledge Synthesis System

OmniAgent is a full-stack AI research assistant powered by **FastAPI**, **LangGraph**, **ChromaDB**, **PyMuPDF/PDFPlumber**, **PostgreSQL**, and **Next.js**.

## Features

- **Autonomous Research Mode**: Expands queries, searches **arXiv**, **Semantic Scholar**, and **Crossref**, deduplicates and ranks papers, extracts accessible PDFs/abstracts, and synthesizes citation-backed answers.
- **Document-Based Research Mode**: Upload multiple PDFs, extract text with page preservation, apply semantic chunking, index in ChromaDB with strict user isolation, and compare findings across documents.
- **7-Agent LangGraph Pipeline**: Research Discovery → Document Analysis → Knowledge Retrieval → Critical Analysis → Synthesis → Verification (with conditional revision loop) → Report Generation.
- **Real-Time Telemetry**: Server-Sent Events (SSE) stream live agent progress to the UI.
- **Downloadable Reports**: Export structured **PDF** (ReportLab), **Markdown**, and **JSON** reports.
- **Contextual Follow-up Chat**: Ask follow-up questions grounded in the session's retrieved evidence.

## Quick Start (Local Development)

### 1. Environment Variables
Copy `.env.example` to `.env` and configure your LLM API key:
```bash
cp .env.example .env
```
Set `LLM_API_KEY` (any OpenAI-compatible provider). For local development without PostgreSQL, `DATABASE_URL=sqlite:///./omniagent.db` works out of the box.

### 2. Backend Setup
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`.

### 4. Docker Compose (PostgreSQL + Redis + Backend + Frontend)
```bash
docker compose up --build
```

## Running Tests
```bash
backend/.venv/Scripts/python -m pytest tests -v
```

## Documentation
- [Architecture](docs/architecture.md)
- [API Documentation](docs/api_documentation.md)

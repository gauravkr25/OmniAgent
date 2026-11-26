# OmniAgent REST API Documentation

Interactive OpenAPI/Swagger docs are available at `http://localhost:8000/docs` when the backend is running.

## Authentication
- `POST /api/auth/register` — Register user and return JWT.
- `POST /api/auth/login` — Authenticate and return JWT.
- `POST /api/auth/logout` — Revoke current JWT.
- `GET /api/auth/me` — Return authenticated user profile.

## Research
- `POST /api/research/query` — Start a research session (`autonomous`, `documents`, or `combined`). Pass `?sync=true` to wait for completion or subscribe to SSE.
- `GET /api/research/{research_id}/events` — Server-Sent Events stream for real-time agent execution progress.
- `GET /api/research/{research_id}` — Get full session details, papers, executions, result, and citations.
- `GET /api/research/{research_id}/history` / `GET /api/research/history` — List user's research sessions.
- `GET /api/research/{research_id}/sources` — List discovered papers for a session.
- `GET /api/research/{research_id}/report?format=pdf|markdown|json` — Download report.
- `GET /api/research/analytics` — Aggregated analytics from stored sessions and agent runs.

## Documents
- `POST /api/documents/upload` — Upload one or more PDF files.
- `GET /api/documents` — List user's uploaded documents (`?q=` search filter).
- `GET /api/documents/{document_id}` — Get document metadata.
- `GET /api/documents/{document_id}/file` — Stream original PDF.
- `DELETE /api/documents/{document_id}` — Delete document, stored PDF, and vector embeddings.

## Follow-up Chat & Reports & System
- `POST /api/chat/message` — Ask a contextual follow-up question on a session.
- `GET /api/chat/{session_id}/history` — Retrieve chat history for a session.
- `POST /api/reports/generate` — Generate report link.
- `GET /api/reports/{report_id}/download?format=pdf|markdown|json` — Download report.
- `GET /api/health` — System health and LLM/vector configuration status.
- `GET /api/agents/status` — Status of the 7 specialized agents.

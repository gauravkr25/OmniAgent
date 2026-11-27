"""Tests for Markdown, Text, Video, and Audio document upload, duplicate handling, and research queries."""
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.document_processing import media_processor
from app.document_processing.media_processor import (
    DocumentValidationError,
    extract_text_or_markdown,
    get_media_type,
)
from app.main import create_app
from app.rag.vector_store import MemoryVectorStore
from app.services.llm import LLMClient, LLMConfig


def _make_test_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'multiformat.db'}",
        upload_dir=str(tmp_path / "uploads"),
        chroma_path=str(tmp_path / "chroma"),
        embedding_provider="local",
        llm_provider="none",
        rate_limit_per_minute=500,
        auth_rate_limit_per_minute=200,
    )
    app = create_app(
        settings=settings,
        vector_store=MemoryVectorStore(),
        llm_client=LLMClient(LLMConfig(provider="none", api_key="", base_url="", model="test")),
    )
    return TestClient(app)


def _auth_headers(client: TestClient, email: str) -> dict[str, str]:
    r = client.post(
        "/api/auth/register",
        json={"name": "Tester", "email": email, "password": "password123"},
    )
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def _make_tiny_mp4_bytes(freq: int = 440) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg, "ffmpeg is required for video test"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "sample.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=160x90:d=1.2",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq}:duration=1.2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(out),
            ],
            check=True,
        )
        return out.read_bytes()


def test_markdown_frontmatter_and_heading_sections():
    md = (
        "---\n"
        "title: Hybrid RAG Architecture Notes\n"
        "author: Alice Researcher, Bob Analyst\n"
        "date: 2025-05-10\n"
        "---\n\n"
        "# Introduction\n\n"
        "Hybrid retrieval combines dense vector search with sparse BM25 matching.\n\n"
        "## Benchmarks\n\n"
        "Recall@20 improves by 11.4 percent on technical documentation.\n"
    ).encode("utf-8")

    extracted = extract_text_or_markdown(md, filename="notes.md")
    assert extracted.title == "Hybrid RAG Architecture Notes"
    assert extracted.authors == ["Alice Researcher", "Bob Analyst"]
    assert extracted.publication_year == 2025
    assert extracted.page_count == 2
    assert len(extracted.pages) == 2
    assert "Hybrid retrieval" in extracted.pages[0].text
    assert "Recall@20" in extracted.pages[1].text


def test_markdown_rejects_binary_payload():
    with pytest.raises(DocumentValidationError):
        extract_text_or_markdown(b"\x00\x01\x02binary-junk", filename="fake.md")


def test_case_1_single_markdown_file_and_research_query(tmp_path: Path):
    client = _make_test_client(tmp_path)
    headers = _auth_headers(client, "single_md@example.com")

    md_bytes = (
        "# OmniAgent Multi-Agent Design\n\n"
        "LangGraph coordinates seven specialized agents with strict citation verification.\n\n"
        "## Vector Isolation\n\n"
        "ChromaDB filters every query by user_id to prevent cross-tenant leaks.\n"
    ).encode("utf-8")

    up = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"files": ("architecture_notes.md", md_bytes, "text/markdown")},
    )
    assert up.status_code == 201, up.text
    doc = up.json()[0]
    assert doc["filename"] == "architecture_notes.md"
    assert doc["title"] == "OmniAgent Multi-Agent Design"
    assert doc["processing_status"] == "ready"
    assert doc["is_duplicate"] is False
    assert doc["page_count"] == 2
    assert doc["chunk_count"] >= 2

    dl = client.get(f"/api/documents/{doc['id']}/file", headers=headers)
    assert dl.status_code == 200
    assert "text/markdown" in dl.headers["content-type"]

    # Query research endpoint with the single Markdown document
    res = client.post(
        "/api/research/query?sync=true",
        headers=headers,
        json={
            "query": "Explain OmniAgent vector isolation",
            "research_mode": "documents",
            "document_ids": [doc["id"]],
        },
    )
    assert res.status_code == 201, res.text
    assert res.json()["document_ids"] == [doc["id"]]

    # Unsupported extension (.exe) is still rejected with clear error message
    bad = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"files": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad.status_code == 400
    assert "Unsupported file format" in bad.json()["detail"]


def test_case_2_multiple_markdown_files(tmp_path: Path):
    client = _make_test_client(tmp_path)
    headers = _auth_headers(client, "multi_md@example.com")

    files = [
        ("files", ("01_EXEC_SUMMARY.md", b"# Executive Summary\n\nOmniAgent automates research.", "text/markdown")),
        ("files", ("03_SLIDE_DECK.md", b"# Slide Deck\n\nSeven agents collaborate via LangGraph.", "text/markdown")),
        ("files", ("05_DEMO_SCRIPT.md", b"# Live Demo\n\nUpload Markdown and MP4 videos.", "text/markdown")),
    ]
    up = client.post("/api/documents/upload", headers=headers, files=files)
    assert up.status_code == 201, up.text
    docs = up.json()
    assert len(docs) == 3
    assert all(d["processing_status"] == "ready" and d["is_duplicate"] is False for d in docs)

    listed = client.get("/api/documents", headers=headers)
    assert listed.status_code == 200
    assert len(listed.json()) == 3


def test_case_3_duplicate_markdown_files_reused_without_duplication(tmp_path: Path):
    client = _make_test_client(tmp_path)
    headers = _auth_headers(client, "dup_md@example.com")

    arch_bytes = (
        "# System Architecture and Diagrams\n\n"
        "FastAPI serves REST and SSE endpoints backed by LangGraph and ChromaDB.\n"
    ).encode("utf-8")

    # Upload first copy
    up1 = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"files": ("02_SYSTEM_ARCHITECTURE_AND_DIAGRAMS.md", arch_bytes, "text/markdown")},
    )
    assert up1.status_code == 201, up1.text
    first = up1.json()[0]
    assert first["is_duplicate"] is False

    # Upload exact duplicate second time
    up2 = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"files": ("02_SYSTEM_ARCHITECTURE_AND_DIAGRAMS.md", arch_bytes, "text/markdown")},
    )
    assert up2.status_code == 201, up2.text
    second = up2.json()[0]
    assert second["is_duplicate"] is True
    assert second["id"] == first["id"]

    # Database must still contain only 1 document row for this user
    listed = client.get("/api/documents", headers=headers).json()
    assert len(listed) == 1

    # Passing duplicate document_ids to /api/research/query deduplicates cleanly
    res = client.post(
        "/api/research/query?sync=true",
        headers=headers,
        json={
            "query": "Summarize the system architecture diagrams",
            "research_mode": "documents",
            "document_ids": [first["id"], second["id"]],
        },
    )
    assert res.status_code == 201, res.text
    assert res.json()["document_ids"] == [first["id"]]

    # Uploading same filename with DIFFERENT content indexes as a new version (never silently discarded)
    updated_bytes = arch_bytes + b"\n## Revision 2\n\nAdded multi-provider failover.\n"
    up3 = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"files": ("02_SYSTEM_ARCHITECTURE_AND_DIAGRAMS.md", updated_bytes, "text/markdown")},
    )
    assert up3.status_code == 201, up3.text
    third = up3.json()[0]
    assert third["is_duplicate"] is False
    assert third["id"] != first["id"]


def test_case_4_single_mp4_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    client = _make_test_client(tmp_path)
    headers = _auth_headers(client, "single_mp4@example.com")

    mp4_bytes = _make_tiny_mp4_bytes(440)
    mock_transcribe = AsyncMock(
        return_value=[
            (0.0, 4.5, "OmniAgent orchestrates seven autonomous LangGraph agents."),
            (4.5, 9.2, "Every factual claim is verified against retrieved evidence cards."),
        ]
    )
    monkeypatch.setattr(media_processor, "transcribe_audio_file", mock_transcribe)

    up = client.post(
        "/api/documents/upload",
        headers=headers,
        files={"files": ("demo_walkthrough.mp4", mp4_bytes, "video/mp4")},
    )
    assert up.status_code == 201, up.text
    doc = up.json()[0]
    assert doc["filename"] == "demo_walkthrough.mp4"
    assert doc["processing_status"] == "ready"
    assert doc["chunk_count"] >= 1
    assert mock_transcribe.await_count == 1

    dl = client.get(f"/api/documents/{doc['id']}/file", headers=headers)
    assert dl.status_code == 200
    assert "video/mp4" in dl.headers["content-type"]
    assert get_media_type("demo_walkthrough.mp4") == "video/mp4"


def test_case_5_mixed_10_files_8_md_with_duplicate_and_2_mp4_plus_validation_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """Reproduces the exact 10-file user selection: 8 Markdown (with duplicate) + 2 MP4 videos."""
    client = _make_test_client(tmp_path)
    headers = _auth_headers(client, "mixed10@example.com")

    mock_transcribe = AsyncMock(
        return_value=[(0.0, 6.0, "Recorded architecture walkthrough demonstrating hybrid RAG and failover.")]
    )
    monkeypatch.setattr(media_processor, "transcribe_audio_file", mock_transcribe)

    dup_arch = b"# System Architecture\n\nSeven agents execute in sequence with verification.\n"
    md_files = [
        ("01_EXECUTIVE_SUMMARY_AND_PROBLEM.md", b"# Executive Summary\n\nResearch overload problem."),
        ("02_SYSTEM_ARCHITECTURE_AND_DIAGRAMS.md", dup_arch),
        ("02_SYSTEM_ARCHITECTURE_AND_DIAGRAMS.md", dup_arch),  # exact duplicate
        ("03_SLIDE_DECK_CONTENT.md", b"# Slide Deck\n\nKey metrics and product slides."),
        ("05_LIVE_DEMO_SCRIPT.md", b"# Demo Script\n\nStep-by-step live walkthrough."),
        ("06_VIVA_QA_BANK.md", b"# Viva QA\n\nTechnical architecture questions and answers."),
        ("07_MODULE_AND_ALGORITHM_CHEATSHEET.md", b"# Cheatsheet\n\nChunking and embeddings overview."),
        ("README.md", b"# OmniAgent\n\nAutonomous multi-agent knowledge synthesis platform."),
    ]
    mp4_1 = _make_tiny_mp4_bytes(440)
    mp4_2 = _make_tiny_mp4_bytes(660)

    uploaded_ids: list[str] = []
    duplicate_flags: list[bool] = []
    for name, content in md_files:
        r = client.post(
            "/api/documents/upload",
            headers=headers,
            files={"files": (name, content, "text/markdown")},
        )
        assert r.status_code == 201, r.text
        d = r.json()[0]
        uploaded_ids.append(d["id"])
        duplicate_flags.append(d["is_duplicate"])

    for idx, mp4_bytes in enumerate((mp4_1, mp4_2), start=1):
        r = client.post(
            "/api/documents/upload",
            headers=headers,
            files={"files": (f"video_demo_{idx}.mp4", mp4_bytes, "video/mp4")},
        )
        assert r.status_code == 201, r.text
        d = r.json()[0]
        uploaded_ids.append(d["id"])
        duplicate_flags.append(d["is_duplicate"])

    # Exactly 1 duplicate flagged out of 10 uploads; 9 unique documents stored (7 unique MD + 2 MP4)
    assert duplicate_flags.count(True) == 1
    assert len(set(uploaded_ids)) == 9
    assert len(client.get("/api/documents", headers=headers).json()) == 9

    # Launch research across all selected files (even with duplicate ID in payload)
    q_res = client.post(
        "/api/research/query?sync=true",
        headers=headers,
        json={
            "query": "Synthesize the architecture, demo walkthrough, and video findings across all uploaded files.",
            "research_mode": "documents",
            "document_ids": uploaded_ids,
        },
    )
    assert q_res.status_code == 201, q_res.text
    assert len(q_res.json()["document_ids"]) == 9

    # Partial failure in multi-file batch is NOT silently discarded (reports failed file clearly)
    mixed_fail = client.post(
        "/api/documents/upload",
        headers=headers,
        files=[
            ("files", ("good_note.md", b"# Good Note\n\nValid markdown content.", "text/markdown")),
            ("files", ("bad_binary.exe", b"MZ-invalid", "application/octet-stream")),
        ],
    )
    assert mixed_fail.status_code == 400
    assert "bad_binary.exe" in mixed_fail.json()["detail"]

    # 422 validation errors are preserved in backend logs for debugging
    with caplog.at_level(logging.WARNING, logger="app.validation"):
        invalid_q = client.post(
            "/api/research/query",
            headers=headers,
            json={"query": "hi", "research_mode": "documents", "document_ids": uploaded_ids},
        )
    assert invalid_q.status_code == 422
    assert isinstance(invalid_q.json()["detail"], list)
    assert any("Request validation failed on POST /api/research/query" in rec.message for rec in caplog.records)

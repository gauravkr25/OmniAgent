from tests.conftest import make_sample_pdf


def _register_and_headers(client, email: str, name: str = "Test User") -> dict[str, str]:
    r = client.post("/api/auth/register", json={"name": name, "email": email, "password": "Password123!"})
    assert r.status_code == 201
    token = r.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_auth_lifecycle(client):
    headers = _register_and_headers(client, "alice@omni.ai", "Alice")
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == "alice@omni.ai"

    out = client.post("/api/auth/logout", headers=headers)
    assert out.status_code == 200

    # Revoked token is rejected
    assert client.get("/api/auth/me", headers=headers).status_code == 401

    # Login works
    login = client.post("/api/auth/login", json={"email": "alice@omni.ai", "password": "Password123!"})
    assert login.status_code == 200


def test_documents_research_reports_and_isolation(client):
    h_alice = _register_and_headers(client, "doc_alice@omni.ai", "Alice")
    h_bob = _register_and_headers(client, "doc_bob@omni.ai", "Bob")

    pdf = make_sample_pdf(["Dense retrieval paired with generation reduces hallucinations."], title="Alice RAG Paper")
    up = client.post(
        "/api/documents/upload",
        headers=h_alice,
        files={"files": ("alice_rag.pdf", pdf, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()[0]["id"]

    # Bob cannot see or use Alice's document
    assert client.get(f"/api/documents/{doc_id}", headers=h_bob).status_code == 404
    bob_res = client.post(
        "/api/research/query?sync=true",
        headers=h_bob,
        json={"query": "What does Alice's paper say?", "research_mode": "documents", "document_ids": [doc_id]},
    )
    assert bob_res.status_code == 403

    # Alice runs document-based research
    res = client.post(
        "/api/research/query?sync=true",
        headers=h_alice,
        json={"query": "Summarize findings on dense retrieval", "research_mode": "documents", "document_ids": [doc_id]},
    )
    assert res.status_code == 201
    data = res.json()
    assert data["status"] == "completed"
    assert data["result"]["verification_status"] == "verified"
    sid = data["id"]

    # History & analytics reflect real session
    hist = client.get("/api/research/history", headers=h_alice)
    assert hist.status_code == 200
    assert len(hist.json()) == 1

    analytics = client.get("/api/research/analytics", headers=h_alice)
    assert analytics.status_code == 200
    assert analytics.json()["completed_sessions"] == 1
    assert analytics.json()["ready_documents"] == 1

    # Report downloads (PDF, Markdown, JSON)
    pdf_rep = client.get(f"/api/research/{sid}/report?format=pdf", headers=h_alice)
    assert pdf_rep.status_code == 200
    assert pdf_rep.content.startswith(b"%PDF-")

    md_rep = client.get(f"/api/research/{sid}/report?format=markdown", headers=h_alice)
    assert md_rep.status_code == 200
    assert "OmniAgent Research Report" in md_rep.text

    # Follow-up chat
    chat = client.post(
        "/api/chat/message",
        headers=h_alice,
        json={"session_id": sid, "message": "What about latency?"},
    )
    assert chat.status_code == 200
    assert chat.json()["role"] == "assistant"

    chat_hist = client.get(f"/api/chat/{sid}/history", headers=h_alice)
    assert chat_hist.status_code == 200
    assert len(chat_hist.json()) == 2

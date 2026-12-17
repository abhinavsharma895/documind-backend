"""Chat + history + isolation. Fake embeddings and fake LLM (no Gemini); needs the Aiven DB in .env."""
import random
import uuid
from io import BytesIO
from types import SimpleNamespace

import pytest
from docx import Document as WordDocument
from fastapi.testclient import TestClient

from database.chunk_store import EMBED_DIM
from database.models import User
from database.session import get_db_session
from main import app

client = TestClient(app)
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[random.random() for _ in range(EMBED_DIM)] for _ in texts]

    def embed_query(self, text):
        return [random.random() for _ in range(EMBED_DIM)]


class FakeLLM:
    calls = 0

    def invoke(self, messages):
        FakeLLM.calls += 1
        return SimpleNamespace(content="The notice period is 30 days [SOURCE 1].")


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    FakeLLM.calls = 0
    monkeypatch.setattr("api.ingest_service.get_embeddings", lambda: FakeEmbeddings())
    monkeypatch.setattr("api.chat_service.get_embeddings", lambda: FakeEmbeddings())
    monkeypatch.setattr("api.chat_service.get_llm", lambda: FakeLLM())


def _docx_bytes(text):
    doc = WordDocument()
    doc.add_paragraph(text)
    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _register_and_login(email, password="password123"):
    assert client.post("/auth/register", json={"email": email, "password": password}).status_code == 201
    r = client.post("/auth/login", data={"username": email, "password": password})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def _delete_users(*emails):
    with get_db_session() as db:
        for user in db.query(User).filter(User.email.in_(emails)).all():
            db.delete(user)
        db.commit()


def test_chat_history_and_isolation():
    a_email = f"{uuid.uuid4().hex}@test.com"
    b_email = f"{uuid.uuid4().hex}@test.com"
    try:
        a = _register_and_login(a_email)
        b = _register_and_login(b_email)

        data = _docx_bytes(f"The notice period is 30 days under clause 14.2. {uuid.uuid4().hex}")
        up = client.post("/documents/upload", files={"file": ("policy.docx", data, DOCX_TYPE)}, headers=a)
        assert up.status_code == 201

        # User A asks a question and gets an answer with sources
        r = client.post("/chat", json={"question": "What is the notice period?"}, headers=a)
        assert r.status_code == 200
        body = r.json()
        assert "30 days" in body["answer"]
        assert body["sources"] and body["sources"][0]["source"] == "policy.docx"
        conv_id = body["conversation_id"]

        # Follow-up in the same conversation
        r2 = client.post("/chat", json={"question": "And clause?", "conversation_id": conv_id}, headers=a)
        assert r2.status_code == 200 and r2.json()["conversation_id"] == conv_id

        detail = client.get(f"/conversations/{conv_id}", headers=a).json()
        assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]
        assert len(client.get("/conversations", headers=a).json()) == 1

        # User B: cannot read, continue or delete A's conversation, and sees no history
        assert client.get(f"/conversations/{conv_id}", headers=b).status_code == 404
        assert client.post("/chat", json={"question": "hi", "conversation_id": conv_id}, headers=b).status_code == 404
        assert client.delete(f"/conversations/{conv_id}", headers=b).status_code == 404
        assert client.get("/conversations", headers=b).json() == []

        # User B has no documents: refusal without calling the model, and no leak of A's text
        calls_before = FakeLLM.calls
        rb = client.post("/chat", json={"question": "What is the notice period?"}, headers=b)
        assert rb.status_code == 200
        assert rb.json()["sources"] == []
        assert "could not find" in rb.json()["answer"].lower()
        assert FakeLLM.calls == calls_before

        # Owner can delete
        assert client.delete(f"/conversations/{conv_id}", headers=a).status_code == 204
        assert client.get("/conversations", headers=a).json() == []
    finally:
        _delete_users(a_email, b_email)


def test_chat_requires_login_and_valid_question():
    assert client.post("/chat", json={"question": "hi"}).status_code == 401
    email = f"{uuid.uuid4().hex}@test.com"
    try:
        h = _register_and_login(email)
        assert client.post("/chat", json={"question": "   "}, headers=h).status_code == 422
    finally:
        _delete_users(email)


def test_save_exchange_endpoint_and_isolation():
    a_email = f"{uuid.uuid4().hex}@test.com"
    b_email = f"{uuid.uuid4().hex}@test.com"
    try:
        a = _register_and_login(a_email)
        b = _register_and_login(b_email)

        r = client.post("/conversations/exchange", json={"question": "Q1?", "answer": "A1."}, headers=a)
        assert r.status_code == 200
        conv_id = r.json()["conversation_id"]

        r2 = client.post(
            "/conversations/exchange",
            json={"question": "Q2?", "answer": "A2.", "conversation_id": conv_id},
            headers=a,
        )
        assert r2.json()["conversation_id"] == conv_id

        detail = client.get(f"/conversations/{conv_id}", headers=a).json()
        assert [m["content"] for m in detail["messages"]] == ["Q1?", "A1.", "Q2?", "A2."]

        # another user cannot write into it, and it is not in their history
        bad = client.post(
            "/conversations/exchange",
            json={"question": "x", "answer": "y", "conversation_id": conv_id},
            headers=b,
        )
        assert bad.status_code == 404
        assert client.get("/conversations", headers=b).json() == []
        assert client.post("/conversations/exchange", json={"question": "x", "answer": "y"}).status_code == 401
    finally:
        _delete_users(a_email, b_email)
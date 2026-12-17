"""API-level auth + isolation tests. Needs the Aiven DB and JWT_SECRET in .env."""
import uuid

from fastapi.testclient import TestClient

from database.crud import create_document
from database.models import User
from database.session import get_db_session
from main import app

client = TestClient(app)


def _register_and_login(email, password="password123"):
    r = client.post("/auth/register", json={"email": email, "password": password})
    assert r.status_code == 201
    r = client.post("/auth/login", data={"username": email, "password": password})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def _delete_users(*emails):
    with get_db_session() as db:
        for u in db.query(User).filter(User.email.in_(emails)).all():
            db.delete(u)
        db.commit()


def test_register_login_me_and_bad_credentials():
    email = f"{uuid.uuid4().hex}@test.com"
    try:
        headers = _register_and_login(email)
        assert client.get("/auth/me", headers=headers).json()["email"] == email

        dup = client.post("/auth/register", json={"email": email, "password": "password123"})
        assert dup.status_code == 409

        bad = client.post("/auth/login", data={"username": email, "password": "wrongpass1"})
        assert bad.status_code == 401
        assert client.get("/auth/me").status_code == 401
    finally:
        _delete_users(email)


def test_users_only_see_their_own_documents():
    a_email = f"{uuid.uuid4().hex}@test.com"
    b_email = f"{uuid.uuid4().hex}@test.com"
    try:
        a_headers = _register_and_login(a_email)
        b_headers = _register_and_login(b_email)

        a_id = client.get("/auth/me", headers=a_headers).json()["id"]
        with get_db_session() as db:
            create_document(db, uuid.UUID(a_id), "secret.pdf", uuid.uuid4().hex)

        assert len(client.get("/documents", headers=a_headers).json()) == 1
        assert client.get("/documents", headers=b_headers).json() == []
    finally:
        _delete_users(a_email, b_email)
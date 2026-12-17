"""User A's chunks must never be returned to user B. Needs the Aiven DB in .env."""
import random
import uuid

from database.chunk_store import EMBED_DIM, store_chunks, vector_search
from database.crud import create_document, create_user
from database.session import get_db_session
from langchain_core.documents import Document


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[random.random() for _ in range(EMBED_DIM)] for _ in texts]


def test_user_b_cannot_see_user_a_chunks():
    with get_db_session() as db:
        a = create_user(db, f"a-{uuid.uuid4().hex}@test.com", "x")
        b = create_user(db, f"b-{uuid.uuid4().hex}@test.com", "x")
        try:
            doc = create_document(db, a.id, "secret.pdf", uuid.uuid4().hex)
            chunks = [Document(page_content="secret text", metadata={"source": "secret.pdf", "page": 1})]
            store_chunks(db, a.id, doc.id, chunks, FakeEmbeddings())

            query = [random.random() for _ in range(EMBED_DIM)]
            assert len(vector_search(db, a.id, query)) == 1
            assert vector_search(db, b.id, query) == []
        finally:
            db.delete(a)
            db.delete(b)
            db.commit()
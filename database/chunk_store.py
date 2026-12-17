"""Store and search chunk embeddings in Postgres (pgvector).

Every query filters by user_id INSIDE the SQL statement, so one user can
never retrieve another user's chunks.
"""
from langchain_core.documents import Document as LCDocument
from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Document, DocumentChunk

EMBED_MODEL = "gemini-embedding-2-preview"
EMBED_DIM = 768  # must match Vector(768) in models.py and your embedding settings


def store_chunks(
    db: Session,
    user_id,
    document_id,
    chunks,
    embeddings,
    batch_size: int = 50,
):
    """Embed LangChain chunks and save them for one user's document."""
    texts = [c.page_content for c in chunks]

    vectors = []
    for i in range(0, len(texts), batch_size):
        vectors.extend(embeddings.embed_documents(texts[i : i + batch_size]))

    if vectors and len(vectors[0]) != EMBED_DIM:
        raise ValueError(
            f"Embedding size is {len(vectors[0])}, expected {EMBED_DIM}. "
            "Set output_dimensionality on your embeddings and Vector(...) in models.py."
        )

    rows = [
        DocumentChunk(
            document_id=document_id,
            user_id=user_id,
            chunk_index=index,
            content=chunk.page_content,
            page_number=chunk.metadata.get("page"),
            embedding=vector,
            chunk_metadata=dict(chunk.metadata),
            embedding_model=EMBED_MODEL,
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]
    db.add_all(rows)

    document = db.get(Document, document_id)
    if document is not None:
        document.status = "ready"

    db.commit()
    return len(rows)


def vector_search(db: Session, user_id, query_vector, k: int = 4, document_ids=None):
    """Nearest chunks by cosine distance, restricted to this user."""
    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.user_id == user_id)
        .order_by(DocumentChunk.embedding.cosine_distance(query_vector))
        .limit(k)
    )
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
    return list(db.scalars(stmt))


def load_user_chunks(db: Session, user_id, document_ids=None):
    """All of this user's chunks (used to build the BM25 index)."""
    stmt = select(DocumentChunk).where(DocumentChunk.user_id == user_id)
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))
    return list(db.scalars(stmt))


def to_documents(rows):
    """Convert DB rows back to LangChain Documents (works with your RRF + prompt code)."""
    return [
        LCDocument(page_content=r.content, metadata=dict(r.chunk_metadata or {}))
        for r in rows
    ]
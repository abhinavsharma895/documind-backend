"""Turn an uploaded file or a URL into chunks + embeddings saved in Postgres for one user."""
import hashlib
import ipaddress
import logging
import os
import socket
from functools import lru_cache
from io import BytesIO
from urllib.parse import urlparse

import requests
from fastapi import HTTPException
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.orm import Session

from database.chunk_store import EMBED_DIM, EMBED_MODEL, store_chunks
from database.models import Document
from u1.ingestion_pipeline import load_uploaded_file, load_url

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {"pdf", "docx"}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


@lru_cache
def get_embeddings():
    # Check that your installed langchain-google-genai accepts output_dimensionality here.
    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, output_dimensionality=EMBED_DIM)


class NamedBytesIO(BytesIO):
    """Gives in-memory bytes a .name, which your loaders expect."""

    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name


def _split(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)


def _already_uploaded(db: Session, user_id, file_hash: str) -> bool:
    return (
        db.query(Document)
        .filter(Document.user_id == user_id, Document.file_hash == file_hash)
        .first()
        is not None
    )


def _index(db: Session, user_id, filename, file_hash, file_type, documents):
    chunks = _split(documents)
    if not chunks:
        raise HTTPException(422, "No readable text found in this source")

    document = Document(
        user_id=user_id,
        filename=filename,
        file_hash=file_hash,
        file_type=file_type,
        status="processing",
    )
    db.add(document)
    db.commit()
    db.refresh(document)

    try:
        count = store_chunks(db, user_id, document.id, chunks, get_embeddings())
    except Exception:
        logger.exception("Embedding/storing failed for %s", filename)
        db.rollback()
        db.delete(document)  # so the user can retry the same file
        db.commit()
        raise HTTPException(502, "Could not process this document. Please try again.")

    db.refresh(document)
    return document, count


def ingest_file(db: Session, user_id, upload_name: str | None, data: bytes):
    name = os.path.basename(upload_name or "")[:255]
    extension = name.lower().rsplit(".", 1)[-1] if "." in name else ""

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, "Only .pdf and .docx files are supported")
    if not data:
        raise HTTPException(422, "The file is empty")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")

    file_hash = hashlib.sha256(data).hexdigest()
    if _already_uploaded(db, user_id, file_hash):
        raise HTTPException(409, "You already uploaded this file")

    try:
        documents = load_uploaded_file(NamedBytesIO(data, name))
    except Exception:
        logger.exception("Could not read %s", name)
        raise HTTPException(422, "Could not read this file. Is it corrupted?")

    return _index(db, user_id, name, file_hash, extension, documents)


def _check_public_url(url: str):
    """Block localhost / private network addresses so users can't make the server call internal services."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(422, "Please provide a valid http or https URL")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parsed.hostname, None)}
    except socket.gaierror:
        raise HTTPException(422, "Could not resolve this website address")
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise HTTPException(400, "This address is not allowed")


def ingest_url(db: Session, user_id, url: str):
    url = url.strip()
    if len(url) > 255:
        raise HTTPException(422, "URL is too long (max 255 characters)")
    _check_public_url(url)

    file_hash = hashlib.sha256(url.encode()).hexdigest()
    if _already_uploaded(db, user_id, file_hash):
        raise HTTPException(409, "You already added this URL")

    try:
        documents = load_url(url)
    except ValueError as error:
        raise HTTPException(422, str(error))
    except requests.RequestException:
        raise HTTPException(502, "Could not fetch this website")

    return _index(db, user_id, url, file_hash, "webpage", documents)
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from api.ingest_service import MAX_FILE_BYTES, ingest_file, ingest_url
from api.schemas import DocumentOut, UploadOut, UrlRequest
from api.security import get_current_user
from database.crud import delete_document, get_user_documents
from database.models import User
from database.session import get_db

router = APIRouter(prefix="/documents", tags=["documents"])


def _upload_out(document, chunk_count):
    return UploadOut(**DocumentOut.model_validate(document).model_dump(), chunks=chunk_count)


@router.get("", response_model=list[DocumentOut])
def list_documents(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Only the logged-in user's documents."""
    return get_user_documents(db, user.id)


@router.post("/upload", response_model=UploadOut, status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    data = file.file.read(MAX_FILE_BYTES + 1)  # never read more than the limit + 1 byte
    document, count = ingest_file(db, user.id, file.filename, data)
    return _upload_out(document, count)


@router.post("/url", response_model=UploadOut, status_code=status.HTTP_201_CREATED)
def add_url(
    body: UrlRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    document, count = ingest_url(db, user.id, body.url)
    return _upload_out(document, count)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_document(
    document_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not delete_document(db, document_id, user.id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
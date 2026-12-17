
from sqlalchemy.orm import Session

from database.models import User, Document


# --------------------------------
# 1. Create User
# --------------------------------

def create_user(db: Session, email: str, hashed_password: str):

    user = User(
        email=email,
        hashed_password=hashed_password
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user


# --------------------------------
# 2. Get User by Email
# --------------------------------

def get_user_by_email(db: Session, email: str):

    return db.query(User).filter(
        User.email == email
    ).first()


# --------------------------------
# 3. Create Document
# --------------------------------

def create_document(
    db: Session,
    user_id,
    filename: str,
    file_hash: str
):

    document = Document(
        user_id=user_id,
        filename=filename,
        file_hash=file_hash,
        file_type="pdf",
        status="uploaded"
    )

    db.add(document)
    db.commit()
    db.refresh(document)

    return document


# --------------------------------
# 4. Get User Documents
# --------------------------------

def get_user_documents(db: Session, user_id):

    return db.query(Document).filter(
        Document.user_id == user_id
    ).all()


# --------------------------------
# 5. Delete User Document
# --------------------------------

def delete_document(db: Session, document_id, user_id):

    document = db.query(Document).filter(
        Document.id == document_id,
        Document.user_id == user_id
    ).first()

    if document:
        db.delete(document)
        db.commit()
        return True

    return False


from contextlib import contextmanager

from sqlalchemy.orm import sessionmaker, Session

from database.connection import engine


# ----------------------------------
# 1. Create Session Factory
# ----------------------------------

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False
)


# ----------------------------------
# 2. Get Database Session
# ----------------------------------

def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()


# ----------------------------------
# 3. Session Context Manager
# ----------------------------------

@contextmanager
def get_db_session():

    db = SessionLocal()

    try:
        yield db

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()

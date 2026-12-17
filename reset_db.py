from sqlalchemy import text

from database.connection import engine
from database.init_db import initialize_database

with engine.begin() as connection:
    connection.execute(text(
        "DROP TABLE IF EXISTS messages, conversations, document_chunks, documents, users CASCADE"
    ))
print("Dropped old tables")

initialize_database()
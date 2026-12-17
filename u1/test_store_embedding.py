
import os
from pathlib import Path
from database import engine
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sqlalchemy import text

from database import engine


# Load root .env
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)


# Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


# Generate embedding
content = "Python is a programming language"
vector = embeddings.embed_query(content)


# Create table
create_table_query = """
CREATE TABLE IF NOT EXISTS embedding_test (
    id SERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding VECTOR(3072)
);
"""


# Insert embedding
insert_query = text("""
    INSERT INTO embedding_test (content, embedding)
    VALUES (:content, CAST(:embedding AS vector))
    RETURNING id;
""")


# Retrieve stored data
select_query = text("""
    SELECT id, content,
           vector_dims(embedding) AS dimensions
    FROM embedding_test
    ORDER BY id DESC
    LIMIT 5;
""")


try:
    with engine.begin() as connection:

        connection.execute(text(create_table_query))

        result = connection.execute(
            insert_query,
            {
                "content": content,
                "embedding": str(vector)
            }
        )

        inserted_id = result.scalar_one()

        print("Embedding stored successfully!")
        print("Inserted ID:", inserted_id)

        rows = connection.execute(select_query).fetchall()

        print("\nStored embeddings:")

        for row in rows:
            print(row)

except Exception as e:
    print("Error:", e)

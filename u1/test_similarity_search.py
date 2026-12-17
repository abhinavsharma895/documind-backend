
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sqlalchemy import text

from database import engine


# Load environment variables
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)


# Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


# User query
query = "Which language is used for software development?"


# Generate query embedding
query_vector = embeddings.embed_query(query)


# Similarity search using cosine distance
search_query = text("""
    SELECT
        id,
        content,
        embedding <=> CAST(:vector AS vector) AS distance
    FROM embedding_test
    ORDER BY embedding <=> CAST(:vector AS vector)
    LIMIT 3;
""")


try:
    with engine.connect() as connection:

        results = connection.execute(
            search_query,
            {"vector": str(query_vector)}
        ).fetchall()

        print("\nSimilarity Search Results:")

        for result in results:
            print("ID:", result.id)
            print("Content:", result.content)
            print("Cosine Distance:", result.distance)
            print("-" * 40)

except Exception as e:
    print("Error:", e)

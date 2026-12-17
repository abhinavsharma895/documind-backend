
from sqlalchemy import text

from database.connection import engine
from database.models import Base


def initialize_database():

    try:
        # Step 1: Enable pgvector extension
        with engine.begin() as connection:
            connection.execute(
                text("CREATE EXTENSION IF NOT EXISTS vector;")
            )

        # Step 2: Create database tables
        Base.metadata.create_all(bind=engine)

        print("Database tables created successfully!")

        # Step 3: Display table names
        print("\nCreated tables:")

        for table in Base.metadata.sorted_tables:
            print("-", table.name)

    except Exception as e:
        print("Database initialization failed!")
        print("Error:", e)


if __name__ == "__main__":
    initialize_database()

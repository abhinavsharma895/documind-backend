import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# --------------------------------------------------
# 1. Load environment variables from project root
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH, override=True)


# --------------------------------------------------
# 2. Read PostgreSQL credentials
# --------------------------------------------------

PGUSER = os.getenv("PGUSER")
PGPASSWORD = os.getenv("PGPASSWORD")
PGHOST = os.getenv("PGHOST")
PGPORT = os.getenv("PGPORT")
PGDATABASE = os.getenv("PGDATABASE")


# --------------------------------------------------
# 3. Validate environment variables
# --------------------------------------------------

required_variables = {
    "PGUSER": PGUSER,
    "PGPASSWORD": PGPASSWORD,
    "PGHOST": PGHOST,
    "PGPORT": PGPORT,
    "PGDATABASE": PGDATABASE,
}

missing_variables = [
    key for key, value in required_variables.items()
    if not value
]

if missing_variables:
    raise ValueError(
        f"Missing environment variables: {', '.join(missing_variables)}"
    )


# --------------------------------------------------
# 4. Create database URL safely
# --------------------------------------------------

database_url = URL.create(
    drivername="postgresql+psycopg",
    username=PGUSER,
    password=PGPASSWORD,
    host=PGHOST,
    port=int(PGPORT),
    database=PGDATABASE,
    query={"sslmode": "require"}
)


# --------------------------------------------------
# 5. Create SQLAlchemy engine
# --------------------------------------------------

engine = create_engine(
    database_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    pool_recycle=1800
)


# --------------------------------------------------
# 6. Database connection function
# --------------------------------------------------

def get_engine():
    return engine


# --------------------------------------------------
# 7. Test database connection
# --------------------------------------------------

def test_connection():
    try:
        with engine.connect() as connection:

            result = connection.execute(
                text("SELECT version();")
            )

            print("Aiven connected successfully!")
            print(result.scalar())

            return True

    except Exception as e:
        print("Database connection failed!")
        print("Error:", e)

        return False


# --------------------------------------------------
# 8. Close database connections
# --------------------------------------------------

def close_database():
    engine.dispose()


# --------------------------------------------------
# 9. Run test directly
# --------------------------------------------------

if __name__ == "__main__":
    test_connection()

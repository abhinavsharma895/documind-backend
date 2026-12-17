from sqlalchemy import text

from database.session import get_db_session


with get_db_session() as db:

    result = db.execute(
        text("SELECT version();")
    )

    print("Session working successfully!")
    print(result.scalar())
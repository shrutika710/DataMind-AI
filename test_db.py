from sqlalchemy import text
from database.connection import engine

try:
    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1"))
        print("Database Connected Successfully!")
        print("Test Result:", result.scalar())

except Exception as e:
    print("Database Connection Failed!")
    print(e)
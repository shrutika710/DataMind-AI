from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from urllib.parse import quote_plus
import os

DB_PASSWORD = os.getenv("DB_PASSWORD", "Shrutika@710")

DATABASE_URL = (
    f"postgresql+psycopg2://postgres:{quote_plus(DB_PASSWORD)}"
    "@localhost:5432/datamind_ai"
)

engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()
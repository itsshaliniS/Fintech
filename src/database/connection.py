import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

Base = declarative_base()
_engine = None
_session_factory = None


def get_engine():
    global _engine
    if _engine is None:
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise RuntimeError(
                "DATABASE_URL is not set. Configure it in .env or the environment."
            )
        connect_args = {}
        if database_url.startswith("postgresql"):
            connect_args = {"connect_timeout": 2}
        elif database_url.startswith("sqlite"):
            connect_args = {"check_same_thread": False}
        _engine = create_engine(database_url, pool_pre_ping=True, connect_args=connect_args)
    return _engine


def SessionLocal():
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=get_engine(),
        )
    return _session_factory()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

import os
import time
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:postgres@localhost:5432/langchain_app",
)
DB_INIT_RETRY_SECONDS = int(os.getenv("DB_INIT_RETRY_SECONDS", "60"))
DB_INIT_RETRY_INTERVAL_SECONDS = float(os.getenv("DB_INIT_RETRY_INTERVAL_SECONDS", "2"))

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
Base = declarative_base()


def init_db() -> None:
    # Delayed import to avoid circular dependency.
    import models  # noqa: F401

    deadline = time.time() + max(DB_INIT_RETRY_SECONDS, 1)
    last_error = None

    while time.time() <= deadline:
        try:
            Base.metadata.create_all(bind=engine)
            return
        except OperationalError as exc:
            last_error = exc
            message = str(exc).lower()
            transient = (
                "starting up" in message
                or "connection refused" in message
                or "could not connect" in message
                or "server closed the connection unexpectedly" in message
            )
            if not transient:
                raise
            time.sleep(DB_INIT_RETRY_INTERVAL_SECONDS)

    if last_error is not None:
        raise last_error

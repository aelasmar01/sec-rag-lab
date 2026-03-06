from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from src.core.config import get_settings


def create_db_engine(database_url: str | None = None) -> Engine:
    settings = get_settings()
    return create_engine(
        database_url or settings.database_url,
        future=True,
        pool_pre_ping=True,
    )


SessionLocal = sessionmaker(bind=create_db_engine(), autoflush=False, autocommit=False, future=True)


@contextmanager
def session_scope(database_url: str | None = None) -> Iterator[Session]:
    """Provide a transactional scope around a series of operations."""
    if database_url is None:
        session = SessionLocal()
    else:
        session = sessionmaker(
            bind=create_db_engine(database_url),
            autoflush=False,
            autocommit=False,
            future=True,
        )()

    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

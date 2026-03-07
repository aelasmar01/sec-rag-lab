from __future__ import annotations

from collections.abc import Generator

from sqlalchemy.orm import Session
from src.db.session import session_scope


def get_db_session() -> Generator[Session, None, None]:
    with session_scope() as session:
        yield session

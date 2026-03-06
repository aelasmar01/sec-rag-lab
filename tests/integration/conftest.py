import os
from collections.abc import Generator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session


@pytest.fixture(scope="session")
def test_database_url() -> str:
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not configured")
    return url


@pytest.fixture(scope="session")
def migrated_database(test_database_url: str) -> Generator[str, None, None]:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", test_database_url)

    command.upgrade(cfg, "head")
    yield test_database_url
    command.downgrade(cfg, "base")


@pytest.fixture()
def db_engine(migrated_database: str) -> Engine:
    return create_engine(migrated_database, future=True)


@pytest.fixture()
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    with Session(db_engine) as session:
        yield session
        session.rollback()

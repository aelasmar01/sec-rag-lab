from __future__ import annotations

import pytest
from sqlalchemy import inspect
from sqlalchemy.engine import Engine


@pytest.mark.integration
def test_expected_tables_exist(db_engine: Engine) -> None:
    inspector = inspect(db_engine)
    tables = set(inspector.get_table_names())

    expected = {
        "documents",
        "chunks",
        "embedding_metadata",
        "chunk_embeddings",
        "entities",
        "relationships",
        "query_runs",
        "retrieval_results",
        "answer_evaluations",
    }

    assert expected.issubset(tables)

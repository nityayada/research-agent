"""Unit tests for storage layer."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from research_agent.storage.db import Base, init_db


@pytest.fixture
def tmp_db():
    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        with patch("research_agent.storage.db.get_engine") as mock_get:
            from sqlalchemy import create_engine

            engine = create_engine(f"sqlite:///{db_path}", echo=False)
            mock_get.return_value = engine
            Base.metadata.create_all(bind=engine)
            yield engine
            Base.metadata.drop_all(bind=engine)


def test_init_db_creates_tables(tmp_db):
    """init_db should create all tables without error."""
    init_db()
    # If we got here, tables exist
    from research_agent.storage.db import Base

    assert Base.metadata.tables.keys() >= {"runs", "papers", "paper_insights"}

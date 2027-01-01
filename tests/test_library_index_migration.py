import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from alembic.config import Config

from alembic import command


def test_index_follows_meeting_deletion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "library.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{path}")
    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).resolve().parents[1] / "alembic"))
    command.upgrade(cfg, "head")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("INSERT INTO users (id, email, username, password_hash) VALUES ('u','u','u','')")
        db.execute(
            "INSERT INTO saved_transcriptions (id, user_id, title, full_text) VALUES ('m','u','a','b')"
        )
        db.execute(
            "INSERT INTO library_embeddings (id, revision, encoder, vectors) VALUES ('m',0,'v1',?)",
            (b"example",),
        )
        db.execute("DELETE FROM saved_transcriptions WHERE id='m'")
        assert not db.execute("SELECT id FROM library_embeddings").fetchall()
    command.downgrade(cfg, "016_library_tags")
    with closing(sqlite3.connect(path)) as db:
        assert not db.execute("SELECT name FROM sqlite_master WHERE name='library_embeddings'").fetchall()

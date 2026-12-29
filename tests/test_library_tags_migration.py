import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import create_engine

from alembic import command
from gigaam_transcriber.database import Base
from tools.migrate_sqlite_to_postgres import (
    get_table_stats_sync,
    plan_copy_tables,
    reflect_source,
)


def test_tag_migration_preserves_meetings_and_supports_copy_to_postgres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "migrated.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{path}")
    # Loading alembic.ini replaces the logging handlers of the entire pytest process.
    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).resolve().parents[1] / "alembic"))
    command.upgrade(cfg, "015_transcript_studio")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "INSERT INTO users (id, email, username, password_hash) VALUES ('owner', ?, 'owner', '')",
            ("owner@example.test",),
        )
        db.execute(
            "INSERT INTO saved_transcriptions (id, user_id, title, full_text) "
            "VALUES ('meeting', 'owner', 'Title', 'Text')"
        )

    command.upgrade(cfg, "016_library_tags")
    tag_id = str(uuid.uuid4())
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute(
            "INSERT INTO saved_transcription_tags (id, transcription_id, label, label_key) "
            "VALUES (?, 'meeting', 'Ёж', 'ёж')",
            (tag_id,),
        )
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "INSERT INTO saved_transcription_tags (id, transcription_id, label, label_key) "
                "VALUES (?, 'meeting', 'ЁЖ', 'ёж')",
                (str(uuid.uuid4()),),
            )

    source = create_engine(f"sqlite:///{path}")
    try:
        reflected, names = reflect_source(source)
        tables = plan_copy_tables(Base.metadata, reflected, names)
        stats = get_table_stats_sync(source, tables)
        assert stats["saved_transcription_tags"] == (1, tag_id, tag_id)
        assert stats["saved_transcriptions"] == (1, "meeting", "meeting")
    finally:
        source.dispose()

    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("DELETE FROM saved_transcriptions WHERE id='meeting'")
        assert db.execute("SELECT id FROM saved_transcription_tags").fetchall() == []
        db.rollback()

    command.downgrade(cfg, "015_transcript_studio")
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT id FROM saved_transcriptions").fetchall() == [("meeting",)]
        assert db.execute(
            "SELECT name FROM sqlite_master WHERE name='saved_transcription_tags'"
        ).fetchall() == []

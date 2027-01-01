"""PostgreSQL search projections; installing extensions stays with the DBA."""

from alembic import op

revision = "018_library_chunks"
down_revision = "017_library_embeddings"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_context().dialect.name != "postgresql":
        return
    op.execute("""
        DO $migration$
        BEGIN
        IF EXISTS (SELECT FROM pg_extension WHERE extname='vector') THEN
        CREATE TABLE library_chunks (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            meeting_id varchar(36) NOT NULL REFERENCES saved_transcriptions(id) ON DELETE CASCADE,
            revision integer NOT NULL,
            position integer NOT NULL,
            embedding vector(1024) NOT NULL,
            tokens tsvector NOT NULL,
            UNIQUE (meeting_id, position)
        );
        CREATE INDEX library_cosine ON library_chunks USING hnsw (embedding vector_cosine_ops);
        CREATE INDEX library_russian ON library_chunks USING gin (tokens);
        END IF;
        END
        $migration$
    """)


def downgrade() -> None:
    if op.get_context().dialect.name == "postgresql":
        op.execute("DROP TABLE IF EXISTS library_chunks")
        op.execute("DELETE FROM library_embeddings WHERE encoder LIKE 'pg2:%'")

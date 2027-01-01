"""Cache versioned embeddings, never transcript text."""

import sqlalchemy as sa

from alembic import op

revision = "017_library_embeddings"
down_revision = "016_library_tags"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "library_embeddings",
        sa.Column(
            "id", sa.String(36), sa.ForeignKey("saved_transcriptions.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("encoder", sa.Text(), nullable=False),
        sa.Column("vectors", sa.LargeBinary(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("library_embeddings")

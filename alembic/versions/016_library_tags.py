"""Store private, casefold-unique labels per saved transcription."""

import sqlalchemy as sa

from alembic import op

revision = "016_library_tags"
down_revision = "015_transcript_studio"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "saved_transcription_tags",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "transcription_id",
            sa.String(36),
            sa.ForeignKey("saved_transcriptions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("label", sa.String(40), nullable=False),
        sa.Column("label_key", sa.Text(), nullable=False),
        sa.UniqueConstraint("transcription_id", "label_key", name="uq_saved_transcription_tag"),
    )


def downgrade() -> None:
    op.drop_table("saved_transcription_tags")

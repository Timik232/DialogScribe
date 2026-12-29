"""Personal transcript options, important moments and private edit history."""

import sqlalchemy as sa

from alembic import op

revision = "015_transcript_studio"
down_revision = "014_job_checkpoints"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("user_settings", sa.Column("transcript_options", sa.JSON(), nullable=True))
    op.add_column("saved_transcriptions", sa.Column("highlights", sa.JSON(), nullable=True))
    for name in ("revision", "analysis_revision"):
        op.add_column("saved_transcriptions", sa.Column(name, sa.Integer(), nullable=False, server_default="0"))
    op.create_table(
        "transcript_versions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("transcription_id", sa.String(36), sa.ForeignKey("saved_transcriptions.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("snapshot", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("transcription_id", "revision", name="uq_transcript_version"),
    )


def downgrade() -> None:
    op.drop_table("transcript_versions")
    for name in ("analysis_revision", "revision", "highlights"):
        op.drop_column("saved_transcriptions", name)
    op.drop_column("user_settings", "transcript_options")

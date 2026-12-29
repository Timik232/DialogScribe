"""Keep a private plan and one row per completed ASR request."""

import sqlalchemy as sa

from alembic import op

revision = "014_job_checkpoints"
down_revision = "013_transcription_jobs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "transcription_checkpoints",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "job_id", sa.String(36),
            sa.ForeignKey("transcription_jobs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("part", sa.Integer(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.UniqueConstraint("job_id", "part", name="uq_checkpoint_job_part"),
    )


def downgrade() -> None:
    op.drop_table("transcription_checkpoints")

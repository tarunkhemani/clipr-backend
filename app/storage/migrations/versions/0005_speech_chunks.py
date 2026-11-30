"""Retain immutable combined analyses and their individually reusable chunks."""
from alembic import op
import sqlalchemy as sa

revision = "0005"
down_revision = "0004"


def upgrade():
    op.create_table("speech_analysis_chunks",
        sa.Column("analysis_id", sa.String(32), sa.ForeignKey("speech_analyses.id"), primary_key=True),
        sa.Column("chunk_id", sa.String(32), sa.ForeignKey("speech_analyses.id"), primary_key=True),
        sa.Column("position", sa.Integer, nullable=False),
        sa.UniqueConstraint("analysis_id", "position"))
    op.create_index("speech_analysis_chunks_child", "speech_analysis_chunks", ["chunk_id"])
    for operation in ("UPDATE", "DELETE"):
        op.execute(f"CREATE TRIGGER speech_chunks_no_{operation.lower()} BEFORE {operation} ON speech_analysis_chunks BEGIN SELECT RAISE(ABORT, 'Speech chunk links are immutable'); END")


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

"""Separate immutable speech analyses and raw response assets; preserve earlier revisions."""
from alembic import op
import sqlalchemy as sa

revision = "0004"
down_revision = "0003"


def upgrade():
    op.create_table("speech_analyses",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("source_asset_id", sa.String(32), sa.ForeignKey("assets.id"), nullable=False),
        sa.Column("proxy_id", sa.String(32), sa.ForeignKey("analysis_proxies.id")),
        sa.Column("raw_response_asset_id", sa.String(32), sa.ForeignKey("assets.id")),
        sa.Column("input_hash", sa.String(64), nullable=False),
        sa.Column("record", sa.JSON, nullable=False))
    op.create_index("speech_analyses_source", "speech_analyses", ["source_asset_id"])
    op.create_index("speech_analyses_input", "speech_analyses", ["input_hash"])
    for operation in ("UPDATE", "DELETE"):
        op.execute(f"CREATE TRIGGER speech_analyses_no_{operation.lower()} BEFORE {operation} ON speech_analyses BEGIN SELECT RAISE(ABORT, 'Speech analyses are immutable'); END")


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

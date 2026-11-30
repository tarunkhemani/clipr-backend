"""Immutable source/proxy/frame-map links, without rewriting source records."""
from alembic import op
import sqlalchemy as sa

revision = "0003"
down_revision = "0002"


def upgrade():
    op.create_table("analysis_proxies",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("source_asset_id", sa.String(32), sa.ForeignKey("assets.id"), nullable=False),
        sa.Column("proxy_asset_id", sa.String(32), sa.ForeignKey("assets.id"), nullable=False),
        sa.Column("frame_map_asset_id", sa.String(32), sa.ForeignKey("assets.id"), nullable=False),
        sa.Column("input_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("record", sa.JSON, nullable=False))
    op.create_index("analysis_proxies_source", "analysis_proxies", ["source_asset_id"])
    for operation in ("UPDATE", "DELETE"):
        op.execute(f"CREATE TRIGGER analysis_proxies_no_{operation.lower()} BEFORE {operation} ON analysis_proxies BEGIN SELECT RAISE(ABORT, 'Analysis proxies are immutable'); END")


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

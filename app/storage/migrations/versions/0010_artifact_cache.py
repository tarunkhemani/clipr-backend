"""Append-only cache validation/rejection evidence; allow proxy replacement."""
from alembic import op
import sqlalchemy as sa

revision = "0010"
down_revision = "0009"


def upgrade():
    connection = op.get_bind()
    # SQLite cannot drop an unnamed UNIQUE constraint in place. Defer references
    # only during this copy, then verify every relationship before restoring
    # immediate checking. All source/proxy IDs and records survive unchanged.
    connection.exec_driver_sql("PRAGMA defer_foreign_keys=ON")
    with op.batch_alter_table("analysis_proxies", recreate="always",
            naming_convention={"uq": "uq_%(table_name)s_%(column_0_name)s"}) as batch:
        batch.drop_constraint("uq_analysis_proxies_input_hash", type_="unique")
    if connection.exec_driver_sql("PRAGMA foreign_key_check").first() is not None:
        raise RuntimeError("Cache migration found invalid asset relationships")
    connection.exec_driver_sql("PRAGMA defer_foreign_keys=OFF")
    op.create_index("analysis_proxies_input", "analysis_proxies", ["input_hash"])
    for operation in ("UPDATE", "DELETE"):
        op.execute(f"CREATE TRIGGER analysis_proxies_no_{operation.lower()} BEFORE {operation} ON analysis_proxies BEGIN SELECT RAISE(ABORT, 'Analysis proxies are immutable'); END")
    op.create_table("artifact_cache",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("namespace", sa.String(32), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False),
        sa.Column("input_hash", sa.String(64), nullable=False),
        sa.Column("record_id", sa.String(32), nullable=False),
        sa.Column("record", sa.JSON, nullable=False),
        sa.UniqueConstraint("namespace", "scope", "input_hash", "record_id"))
    op.create_index("artifact_cache_lookup", "artifact_cache", ["namespace", "scope", "input_hash", "id"])
    op.create_table("artifact_cache_assets",
        sa.Column("cache_id", sa.Integer, sa.ForeignKey("artifact_cache.id"), primary_key=True),
        sa.Column("asset_id", sa.String(32), sa.ForeignKey("assets.id"), primary_key=True))
    op.create_table("artifact_cache_rejections",
        sa.Column("cache_id", sa.Integer, sa.ForeignKey("artifact_cache.id"), primary_key=True),
        sa.Column("reason", sa.String(64), nullable=False),
        sa.Column("rejected_at", sa.String(40), nullable=False))
    op.create_table("scene_assets",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("asset_id", sa.String(32), sa.ForeignKey("assets.id"), nullable=False),
        sa.Column("input_hash", sa.String(64), nullable=False),
        sa.Column("record", sa.JSON, nullable=False))
    op.create_index("scene_assets_input", "scene_assets", ["input_hash"])
    for table in ("artifact_cache", "artifact_cache_assets", "artifact_cache_rejections", "scene_assets"):
        for operation in ("UPDATE", "DELETE"):
            op.execute(f"CREATE TRIGGER {table}_no_{operation.lower()} BEFORE {operation} ON {table} BEGIN SELECT RAISE(ABORT, 'Cache evidence is immutable'); END")


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

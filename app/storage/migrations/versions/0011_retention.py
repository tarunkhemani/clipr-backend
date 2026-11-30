"""Separate file lifecycle/ownership from immutable media and processing history."""
from alembic import op
import sqlalchemy as sa

revision = "0011"
down_revision = "0010"


def upgrade():
    op.create_table("retention_objects",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("storage_key", sa.Text, nullable=False, unique=True),
        sa.Column("asset_id", sa.String(32), sa.ForeignKey("assets.id"), unique=True),
        sa.Column("execution_id", sa.String(32), sa.ForeignKey("executions.id")),
        sa.Column("directory", sa.Boolean, nullable=False),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("eligible_us", sa.BigInteger, nullable=False),
        sa.Column("expires_us", sa.BigInteger),
        sa.Column("prepared_us", sa.BigInteger),
        sa.Column("expired_us", sa.BigInteger),
        sa.Column("owner_id", sa.String(32)),
        sa.Column("lease_expires_us", sa.BigInteger),
        sa.Column("manifest", sa.JSON),
        sa.Column("error_code", sa.String(64)))
    op.create_index("retention_ready", "retention_objects", ["state", "expires_us"])
    op.create_table("retention_events",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("object_id", sa.String(32), sa.ForeignKey("retention_objects.id"), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("created_us", sa.BigInteger, nullable=False),
        sa.Column("code", sa.String(64)))
    op.create_table("download_leases",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("asset_id", sa.String(32), sa.ForeignKey("assets.id"), nullable=False),
        sa.Column("created_us", sa.BigInteger, nullable=False),
        sa.Column("lease_expires_us", sa.BigInteger, nullable=False))
    op.create_index("download_asset_leases", "download_leases", ["asset_id", "lease_expires_us"])
    for operation in ("UPDATE", "DELETE"):
        op.execute(f"CREATE TRIGGER retention_events_no_{operation.lower()} BEFORE {operation} ON retention_events BEGIN SELECT RAISE(ABORT, 'Retention events are immutable'); END")
    op.execute("""CREATE TRIGGER retention_expiry_final BEFORE UPDATE ON retention_objects
        WHEN OLD.state = 'expired' BEGIN SELECT RAISE(ABORT, 'File expiry is final'); END""")
    op.execute("""CREATE TRIGGER retention_objects_no_delete BEFORE DELETE ON retention_objects
        BEGIN SELECT RAISE(ABORT, 'File lifecycle history is retained'); END""")
    op.execute("""CREATE TRIGGER retention_plan_immutable BEFORE UPDATE ON retention_objects
        WHEN OLD.state = 'deleting' AND (NEW.storage_key IS NOT OLD.storage_key
            OR NEW.asset_id IS NOT OLD.asset_id OR NEW.execution_id IS NOT OLD.execution_id
            OR NEW.directory IS NOT OLD.directory OR NEW.manifest IS NOT OLD.manifest
            OR NEW.prepared_us IS NOT OLD.prepared_us)
        BEGIN SELECT RAISE(ABORT, 'Prepared deletion plans are immutable'); END""")
    op.execute("""CREATE TRIGGER assets_expired_path BEFORE INSERT ON assets
        WHEN EXISTS (SELECT 1 FROM retention_objects WHERE storage_key = NEW.storage_key AND state IN ('deleting', 'expired'))
        BEGIN SELECT RAISE(ABORT, 'An expired file path cannot be registered'); END""")
    references = {
        "revision_assets": ("asset_id",), "exports": ("asset_id",),
        "artifact_aliases": ("asset_id",), "artifact_cache_assets": ("asset_id",),
        "analysis_proxies": ("source_asset_id", "proxy_asset_id", "frame_map_asset_id"),
        "speech_analyses": ("source_asset_id", "raw_response_asset_id"),
        "narrations": ("audio_asset_id", "raw_timing_asset_id"), "scene_assets": ("asset_id",),
    }
    for table, columns in references.items():
        condition = " OR ".join(f"asset_id = NEW.{column}" for column in columns)
        op.execute(f"""CREATE TRIGGER {table}_expired_reference BEFORE INSERT ON {table}
            WHEN EXISTS (SELECT 1 FROM retention_objects WHERE ({condition}) AND state IN ('deleting', 'expired'))
            BEGIN SELECT RAISE(ABORT, 'An expired asset cannot acquire a new reference'); END""")


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

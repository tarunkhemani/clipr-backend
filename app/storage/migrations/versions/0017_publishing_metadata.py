"""Freeze approved text and retain resumable private upload references."""
from alembic import op
import sqlalchemy as sa

revision = "0017"
down_revision = "0016"


def upgrade():
    if sa.inspect(op.get_bind()).has_table("publishing_metadata"):
        return
    op.create_table("publishing_metadata",
        sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_deliveries.id"), primary_key=True),
        sa.Column("approved_us", sa.BigInteger, nullable=False),
        sa.Column("record", sa.JSON, nullable=False))

    op.create_table("publishing_uploads",
        sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_metadata.delivery_id"), primary_key=True),
        sa.Column("session", sa.LargeBinary),
        sa.Column("video_id", sa.String(128)),
        sa.Column("ready", sa.Boolean, nullable=False, server_default=sa.false()))
    for operation in ("UPDATE", "DELETE"):
        op.execute(f"CREATE TRIGGER publishing_metadata_no_{operation.lower()} "
                   f"BEFORE {operation} ON publishing_metadata BEGIN "
                   "SELECT RAISE(ABORT, 'approved metadata is immutable'); END")


def downgrade():
    # Removing a session or remote video ID could cause a duplicate upload on recovery.
    pass

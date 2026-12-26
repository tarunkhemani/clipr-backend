"""Journal private publishing media and in-flight transfers."""
from alembic import op
import sqlalchemy as sa

revision = "0014"
down_revision = "0013"


def upgrade():
    if sa.inspect(op.get_bind()).has_table("publishing_media"):
        return
    op.create_table("publishing_media",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("batch_id", sa.String(32), nullable=False),
        sa.Column("asset_id", sa.String(32), nullable=False),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("claim_id", sa.String(32)),
        sa.Column("process_after_us", sa.BigInteger, nullable=False),
        sa.Column("retain_until_us", sa.BigInteger),
        sa.Column("error_code", sa.String(40)),
        sa.ForeignKeyConstraint(["batch_id", "asset_id"], ["publishing_files.batch_id", "publishing_files.asset_id"]),
        sa.UniqueConstraint("batch_id", "asset_id"))
    op.create_table("publishing_transfers",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("media_id", sa.String(32), sa.ForeignKey("publishing_media.id"), nullable=False),
        sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_deliveries.id"), nullable=False),
        sa.Column("expires_us", sa.BigInteger, nullable=False))
    op.create_index("ix_publishing_transfers_media_id", "publishing_transfers", ["media_id"])


def downgrade():
    # Keep the journal to recover already-copied files and active transfers after re-upgrade.
    pass

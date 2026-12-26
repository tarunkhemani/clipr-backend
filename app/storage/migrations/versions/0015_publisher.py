"""Fence publisher attempts and retain provider references across restarts."""
from alembic import op
import sqlalchemy as sa

revision = "0015"
down_revision = "0014"


def upgrade():
    if sa.inspect(op.get_bind()).has_table("publishing_dispatch"):
        return
    control = op.create_table("publishing_control",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("paused", sa.Boolean, nullable=False))
    op.bulk_insert(control, [dict(id=1, paused=False)])
    # Rows are allocated on first use, including for previously staged deliveries.
    op.create_table("publishing_dispatch",
        sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_deliveries.id"), primary_key=True),
        sa.Column("claim_id", sa.String(32), sa.ForeignKey("publishing_attempts.id"), unique=True),
        sa.Column("worker_id", sa.String(32)),
        sa.Column("lease_expires_us", sa.BigInteger),
        sa.Column("operation_id", sa.String(32)),
        sa.Column("provider_operation_id", sa.String(128)),
        sa.Column("post_id", sa.String(128)),
        sa.Column("next_attempt_us", sa.BigInteger),
        sa.Column("retries", sa.Integer, nullable=False, server_default="0"),
        sa.Column("polls", sa.Integer, nullable=False, server_default="0"),
        sa.Column("error_code", sa.String(48)))


def downgrade():
    # Keep leases, the global pause and ambiguous sends. A rollback cannot erase
    # the only reference that can distinguish an accepted post from a lost reply.
    pass

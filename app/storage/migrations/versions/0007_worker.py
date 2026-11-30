"""Durable stage plans, fenced execution leases and ordered job events."""
from alembic import op
import sqlalchemy as sa

revision = "0007"
down_revision = "0006"


def upgrade():
    op.create_table("job_queue",
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id"), primary_key=True),
        sa.Column("workflow", sa.String(32), nullable=False),
        sa.Column("payload", sa.JSON, nullable=False),
        sa.Column("results", sa.JSON, nullable=False),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("enqueued_us", sa.BigInteger, nullable=False),
        sa.Column("worker_id", sa.String(32)),
        sa.Column("attempt_id", sa.String(32)),
        sa.Column("lease_expires_us", sa.BigInteger))
    op.create_index("job_queue_ready", "job_queue", ["state", "enqueued_us"])
    op.create_table("worker_slots",
        sa.Column("name", sa.String(32), primary_key=True),
        sa.Column("worker_id", sa.String(32), nullable=False),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id"), nullable=False),
        sa.Column("attempt_id", sa.String(32), nullable=False),
        sa.Column("lease_expires_us", sa.BigInteger, nullable=False))
    op.create_table("worker_heartbeats",
        sa.Column("worker_id", sa.String(32), primary_key=True),
        sa.Column("heartbeat_us", sa.BigInteger, nullable=False),
        sa.Column("lease_expires_us", sa.BigInteger, nullable=False))
    op.create_table("job_events",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id"), nullable=False),
        sa.Column("record", sa.JSON, nullable=False))
    op.create_index("job_events_cursor", "job_events", ["job_id", "id"])


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

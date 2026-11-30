"""Shared resource leases and persistent measured execution budgets."""
from alembic import op
import sqlalchemy as sa

revision = "0009"
down_revision = "0008"


def upgrade():
    op.create_table("executions",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id"), unique=True),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("deadline_us", sa.BigInteger, nullable=False),
        sa.Column("owner_id", sa.String(32)),
        sa.Column("lease_expires_us", sa.BigInteger),
        sa.Column("record", sa.JSON, nullable=False))
    op.create_table("execution_paths",
        sa.Column("execution_id", sa.String(32), sa.ForeignKey("executions.id"), primary_key=True),
        sa.Column("path", sa.Text, primary_key=True),
        sa.Column("directory", sa.Boolean, nullable=False))
    op.create_table("resource_leases",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("execution_id", sa.String(32), sa.ForeignKey("executions.id"), nullable=False),
        sa.Column("owner_id", sa.String(32), nullable=False),
        sa.Column("resource", sa.String(16), nullable=False),
        sa.Column("key", sa.String(128), nullable=False),
        sa.Column("capacity", sa.Integer, nullable=False),
        sa.Column("lease_expires_us", sa.BigInteger, nullable=False))
    op.create_index("resource_leases_capacity", "resource_leases", ["resource", "key", "lease_expires_us"])
    op.create_table("execution_calls",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("execution_id", sa.String(32), sa.ForeignKey("executions.id"), nullable=False),
        sa.Column("record", sa.JSON, nullable=False))
    op.create_index("execution_calls_execution", "execution_calls", ["execution_id", "id"])


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

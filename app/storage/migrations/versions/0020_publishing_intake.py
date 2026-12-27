"""Persist lightweight publishing requests before job admission."""
from alembic import op
import sqlalchemy as sa

revision = "0020"
down_revision = "0019"


def upgrade():
    if sa.inspect(op.get_bind()).has_table("publishing_intake"):
        return
    op.create_table("publishing_intake",
        sa.Column("sequence", sa.Integer, primary_key=True),
        sa.Column("owner_id", sa.Text, nullable=False),
        sa.Column("project_id", sa.String(32), nullable=False),
        sa.Column("revision", sa.Integer, nullable=False),
        sa.Column("client_id", sa.String(128), nullable=False),
        sa.Column("key", sa.String(128), nullable=False),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("request", sa.JSON, nullable=False),
        sa.Column("state", sa.String(24), nullable=False),
        sa.Column("reason", sa.String(64)),
        sa.Column("accepted_us", sa.BigInteger, nullable=False),
        sa.Column("next_check_us", sa.BigInteger),
        sa.Column("checks", sa.Integer, nullable=False, server_default="0"),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id"), unique=True),
        sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]),
        sa.UniqueConstraint("owner_id", "project_id", "client_id", "key"),
        sqlite_autoincrement=True)
    op.create_index("publishing_intake_waiting", "publishing_intake", ["sequence"],
                    sqlite_where=sa.text("state IN ('waiting', 'waiting_storage', 'waiting_capacity')"))


def downgrade():
    # 0019 ignores intake. Keep acknowledged requests for a later re-upgrade.
    pass

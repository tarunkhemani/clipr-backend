"""Keep draft/save receipts without changing old edit or cache records."""
from alembic import op
import sqlalchemy as sa

revision = "0012"
down_revision = "0011"


def upgrade():
    op.create_table("project_drafts",
        sa.Column("project_id", sa.String(32), primary_key=True),
        sa.Column("revision", sa.Integer, primary_key=True),
        sa.Column("save_id", sa.String(32), nullable=False),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("record", sa.JSON, nullable=False),
        sa.UniqueConstraint("project_id", "save_id"),
        sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]))
    op.create_table("project_creation_keys",
        sa.Column("client_id", sa.String(128), primary_key=True),
        sa.Column("key", sa.String(128), primary_key=True),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("project_id", sa.String(32), sa.ForeignKey("projects.id"), nullable=False))
    for table in ("project_drafts", "project_creation_keys"):
        for operation in ("UPDATE", "DELETE"):
            op.execute(f"CREATE TRIGGER {table}_no_{operation.lower()} BEFORE {operation} ON {table} "
                       "BEGIN SELECT RAISE(ABORT, 'Project draft history is immutable'); END")


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

"""Revision-bound jobs/exports and explicit compatibility aliases."""
from alembic import op
import sqlalchemy as sa

revision = "0002"
down_revision = "0001"


def upgrade():
    op.create_table("jobs", sa.Column("id", sa.String(32), primary_key=True),
                    sa.Column("project_id", sa.String(32), nullable=False), sa.Column("revision", sa.Integer, nullable=False),
                    sa.Column("idempotency_key", sa.String(128), nullable=False), sa.Column("record", sa.JSON, nullable=False),
                    sa.UniqueConstraint("project_id", "idempotency_key"),
                    sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]))
    op.create_table("exports", sa.Column("id", sa.String(32), primary_key=True),
                    sa.Column("project_id", sa.String(32), nullable=False), sa.Column("revision", sa.Integer, nullable=False),
                    sa.Column("asset_id", sa.String(32), sa.ForeignKey("assets.id"), nullable=False), sa.Column("record", sa.JSON, nullable=False),
                    sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]))
    op.create_table("artifact_aliases", sa.Column("kind", sa.String(16), primary_key=True),
                    sa.Column("legacy_id", sa.String(64), primary_key=True), sa.Column("item", sa.Integer, primary_key=True),
                    sa.Column("asset_id", sa.String(32), sa.ForeignKey("assets.id"), nullable=False))
    op.create_index("jobs_project", "jobs", ["project_id"])
    op.create_index("exports_project", "exports", ["project_id"])
    for table in ("exports", "assets", "revision_assets"):
        for operation in ("UPDATE", "DELETE"):
            op.execute(f"CREATE TRIGGER {table}_no_{operation.lower()} BEFORE {operation} ON {table} BEGIN SELECT RAISE(ABORT, '{table} records are immutable'); END")


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

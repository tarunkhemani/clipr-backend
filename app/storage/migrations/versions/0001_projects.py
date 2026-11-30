"""Projects, immutable revisions and private asset locations."""
from alembic import op
import sqlalchemy as sa

revision = "0001"
down_revision = None


def upgrade():
    op.create_table("projects", sa.Column("id", sa.String(32), primary_key=True),
                    sa.Column("current_revision", sa.Integer, nullable=False), sa.Column("record", sa.JSON, nullable=False))
    op.create_table("assets", sa.Column("id", sa.String(32), primary_key=True),
                    sa.Column("storage_key", sa.Text, nullable=False, unique=True), sa.Column("record", sa.JSON, nullable=False))
    op.create_table("revisions", sa.Column("project_id", sa.String(32), sa.ForeignKey("projects.id"), primary_key=True),
                    sa.Column("revision", sa.Integer, primary_key=True), sa.Column("record", sa.JSON, nullable=False))
    op.create_table("revision_assets", sa.Column("project_id", sa.String(32), primary_key=True),
                    sa.Column("revision", sa.Integer, primary_key=True), sa.Column("asset_id", sa.String(32), sa.ForeignKey("assets.id"), primary_key=True),
                    sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]))
    for operation in ("UPDATE", "DELETE"):
        op.execute(f"CREATE TRIGGER revisions_no_{operation.lower()} BEFORE {operation} ON revisions BEGIN SELECT RAISE(ABORT, 'Revisions are immutable'); END")


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

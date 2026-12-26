"""Append owner revisions without replacing the original approval."""
from alembic import op
import sqlalchemy as sa

revision = "0019"
down_revision = "0018"


def upgrade():
    if sa.inspect(op.get_bind()).has_table("publishing_edits"):
        return
    op.create_table("publishing_edits",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_metadata.delivery_id"), nullable=False),
        sa.Column("approved_us", sa.BigInteger, nullable=False),
        sa.Column("record", sa.JSON, nullable=False))
    op.create_index("publishing_edit_history", "publishing_edits", ["delivery_id", "id"])
    for operation in ("UPDATE", "DELETE"):
        op.execute(f"CREATE TRIGGER publishing_edits_no_{operation.lower()} "
                   f"BEFORE {operation} ON publishing_edits BEGIN "
                   "SELECT RAISE(ABORT, 'approved metadata is immutable'); END")


def downgrade():
    # Keep the latest consent. Older publishers must stay paused until re-upgrade.
    pass

"""Persist Reel controls independently of clip processing."""
from alembic import op
import sqlalchemy as sa

revision = "0021"
down_revision = "0020"


def upgrade():
    if not sa.inspect(op.get_bind()).has_table("instagram_queue_controls"):
        op.create_table("instagram_queue_controls",
            sa.Column("sequence", sa.Integer, sa.ForeignKey("publishing_intake.sequence"), primary_key=True),
            sa.Column("state", sa.String(12), nullable=False),
            sa.CheckConstraint("state IN ('paused', 'cancelled')"))


def downgrade():
    # Keep owner decisions available if this revision is reapplied.
    pass

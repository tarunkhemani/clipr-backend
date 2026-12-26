"""Keep Reel creation and publication references across a restart."""
from alembic import op
import sqlalchemy as sa

revision = "0018"
down_revision = "0017"


def upgrade():
    if sa.inspect(op.get_bind()).has_table("publishing_reels"):
        return
    op.create_table("publishing_reels",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_metadata.delivery_id"), nullable=False),
        sa.Column("created_us", sa.BigInteger, nullable=False),
        sa.Column("container_id", sa.String(128), unique=True),
        sa.Column("ready_us", sa.BigInteger),
        sa.Column("retired", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("media_id", sa.String(128), unique=True),
        sa.Column("permalink", sa.String(256)))
    op.create_index("one_active_reel", "publishing_reels", ["delivery_id"],
                    unique=True, sqlite_where=sa.text("retired IS 0"))


def downgrade():
    # An earlier publisher must stay paused. Keep unresolved remote references for re-upgrade.
    pass

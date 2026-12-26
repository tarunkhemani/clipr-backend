"""Owner authorization, one-use callbacks and independently supplied originals."""
from alembic import op
import sqlalchemy as sa

revision = "0016"
down_revision = "0015"


def upgrade():
    if sa.inspect(op.get_bind()).has_table("publishing_accounts"):
        return
    op.create_table("publishing_logins",
        sa.Column("platform", sa.String(16), primary_key=True),
        sa.Column("state_hash", sa.String(64), nullable=False),
        sa.Column("session_hash", sa.String(64), nullable=False),
        sa.Column("redirect_uri", sa.Text, nullable=False),
        sa.Column("expires_us", sa.BigInteger, nullable=False),
        sa.Column("claimed", sa.Boolean, nullable=False))

    op.create_table("publishing_accounts",
        sa.Column("platform", sa.String(16), primary_key=True),
        sa.Column("owner_id", sa.String(64), nullable=False),
        sa.Column("account_id", sa.String(128), nullable=False),
        sa.Column("display_name", sa.String(200), nullable=False),
        sa.Column("credentials", sa.LargeBinary, nullable=False),
        sa.Column("version", sa.String(32), nullable=False))

    op.create_table("publishing_originals",
        sa.Column("asset_id", sa.String(32), sa.ForeignKey("assets.id"), primary_key=True),
        sa.Column("owner_id", sa.String(64), nullable=False),
        sa.Column("video_id", sa.String(11), unique=True),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("authorized_us", sa.BigInteger, nullable=False))


def downgrade():
    # Invalidate pending callbacks. Retain the encrypted grants for revocation
    # after re-upgrade, together with the owner's source declarations.
    op.execute("DELETE FROM publishing_logins")

"""Keep approved narration, raw timing and canonical alignment immutable."""
from alembic import op
import sqlalchemy as sa

revision = "0006"
down_revision = "0005"


def upgrade():
    op.create_table("narrations",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("audio_asset_id", sa.String(32), sa.ForeignKey("assets.id")),
        sa.Column("raw_timing_asset_id", sa.String(32), sa.ForeignKey("assets.id")),
        sa.Column("input_hash", sa.String(64), nullable=False),
        sa.Column("record", sa.JSON, nullable=False))
    op.create_index("narrations_input", "narrations", ["input_hash"])
    for operation in ("UPDATE", "DELETE"):
        op.execute(f"CREATE TRIGGER narrations_no_{operation.lower()} BEFORE {operation} ON narrations BEGIN SELECT RAISE(ABORT, 'Narrations are immutable'); END")


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

"""Add storage for opt-in clip publishing and account reservations."""
from alembic import op
import sqlalchemy as sa

revision = "0013"
down_revision = "0012"


def upgrade():
    # Downgrade leaves these tables in place, including delivery identities.
    if not sa.inspect(op.get_bind()).has_table("publishing_intents"):
        op.create_table("publishing_intents",
            sa.Column("job_id", sa.String(32), sa.ForeignKey("submissions.job_id"), primary_key=True),
            sa.Column("source_job_id", sa.String(32), sa.ForeignKey("jobs.id")),
            sa.Column("request", sa.JSON, nullable=False),
            sa.Column("instruction", sa.JSON, nullable=False))
        op.create_table("publishing_batches",
            sa.Column("id", sa.String(32), primary_key=True),
            sa.Column("job_id", sa.String(32), sa.ForeignKey("publishing_intents.job_id"), nullable=False),
            sa.Column("ready_us", sa.BigInteger, nullable=False),
            sa.Column("expanded_us", sa.BigInteger),
            sa.Column("result_state", sa.String(16), nullable=False),
            sa.Column("failed_clip_numbers", sa.JSON, nullable=False),
            sa.Column("holds", sa.JSON, nullable=False))
        op.create_index("publishing_pending_batches", "publishing_batches", ["ready_us", "id"],
            sqlite_where=sa.text("expanded_us IS NULL"))
        op.create_table("publishing_files",
            sa.Column("batch_id", sa.String(32), sa.ForeignKey("publishing_batches.id"), primary_key=True),
            sa.Column("asset_id", sa.String(32), sa.ForeignKey("assets.id"), primary_key=True),
            sa.Column("position", sa.Integer, nullable=False),
            sa.Column("clip_number", sa.Integer, nullable=False),
            sa.Column("sha256", sa.String(64), nullable=False),
            sa.Column("size_bytes", sa.BigInteger, nullable=False),
            sa.Column("is_draft", sa.Boolean, nullable=False),
            sa.Column("protected_until_us", sa.BigInteger),
            sa.UniqueConstraint("batch_id", "position"))
        op.create_index("publishing_file_protection", "publishing_files", ["protected_until_us", "asset_id"],
            sqlite_where=sa.text("protected_until_us IS NOT NULL"))
        op.create_table("publishing_deliveries",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("batch_id", sa.String(32), nullable=False),
            sa.Column("asset_id", sa.String(32), nullable=False),
            sa.Column("state", sa.String(24), nullable=False),
            sa.ForeignKeyConstraint(["batch_id", "asset_id"], ["publishing_files.batch_id", "publishing_files.asset_id"]))
        op.create_table("publishing_reservations",
            sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_deliveries.id"), primary_key=True),
            sa.Column("platform", sa.String(12), nullable=False),
            sa.Column("account_id", sa.String(128), nullable=False),
            sa.Column("sha256", sa.String(64), nullable=False),
            sa.Column("scheduled_us", sa.BigInteger, nullable=False),
            sa.Column("interval_minutes", sa.Integer, nullable=False),
            sa.Column("published_us", sa.BigInteger),
            sa.UniqueConstraint("platform", "account_id", "sha256"),
            sa.UniqueConstraint("platform", "account_id", "scheduled_us"))
        op.create_table("publishing_attempts",
            sa.Column("id", sa.String(32), primary_key=True),
            sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_deliveries.id"), nullable=False, index=True),
            sa.Column("started_us", sa.BigInteger, nullable=False),
            sa.Column("finished_us", sa.BigInteger),
            sa.Column("record", sa.JSON, nullable=False))
    for operation in ("UPDATE", "DELETE"):
        op.execute(f"CREATE TRIGGER IF NOT EXISTS publishing_intents_no_{operation.lower()} "
                   f"BEFORE {operation} ON publishing_intents BEGIN "
                   "SELECT RAISE(ABORT, 'Publishing intents are immutable'); END")


def downgrade():
    # The previous reader can open the database at 0012. Keep publishing
    # receipts and reservations so a later upgrade cannot repeat a delivery.
    pass

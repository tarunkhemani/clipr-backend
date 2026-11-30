"""Scoped submission recovery, atomic admission and observed provider requests."""
import hashlib
import json

from alembic import op
import sqlalchemy as sa

revision = "0008"
down_revision = "0007"


def upgrade():
    op.create_table("submissions",
        sa.Column("client_id", sa.String(128), primary_key=True),
        sa.Column("scope", sa.String(32), primary_key=True),
        sa.Column("key", sa.String(128), primary_key=True),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id"), nullable=False, unique=True))
    op.create_table("job_admissions",
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id"), primary_key=True),
        sa.Column("client_id", sa.String(128), nullable=False),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("created_us", sa.BigInteger, nullable=False),
        sa.Column("record", sa.JSON, nullable=False))
    op.create_index("job_admissions_state", "job_admissions", ["state", "created_us"])
    op.create_table("provider_calls",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id"), nullable=False),
        sa.Column("attempt_id", sa.String(32), nullable=False),
        sa.Column("record", sa.JSON, nullable=False))
    op.create_index("provider_calls_job", "provider_calls", ["job_id", "id"])
    # Existing jobs retain their records and stage hashes. Backfill public v1
    # request identity without treating historical use as newly measured usage.
    connection = op.get_bind()
    jobs = sa.table("jobs", sa.column("record", sa.JSON))
    submissions = sa.table("submissions", sa.column("client_id"), sa.column("scope"),
                           sa.column("key"), sa.column("request_hash"), sa.column("job_id"))
    defaults = {"schema_version": 1, "sequence_id": None, "preview_mode": None, "export_spec": None, "client_id": "local"}
    fields = {*defaults, "project_id", "revision", "kind", "idempotency_key"}
    for record in connection.execute(sa.select(jobs.c.record)).scalars():
        if record["kind"] not in {"analysis", "preview", "export"}:
            continue
        request = {**defaults, **{k: v for k, v in record.items() if k in fields}}
        if request["kind"] == "preview":
            request["preview_mode"] = request["preview_mode"] or "draft"
        checksum = hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        connection.execute(submissions.insert().values(client_id=request["client_id"], scope=request["project_id"],
            key=request["idempotency_key"], request_hash=checksum, job_id=record["id"]))


def downgrade():
    raise RuntimeError("Destructive downgrade is unsupported; restore a verified database backup")

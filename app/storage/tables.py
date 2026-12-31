import sqlalchemy as sa

metadata = sa.MetaData()
projects = sa.Table("projects", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("current_revision", sa.Integer, nullable=False),
    sa.Column("record", sa.JSON, nullable=False))
revisions = sa.Table("revisions", metadata,
    sa.Column("project_id", sa.ForeignKey("projects.id"), primary_key=True),
    sa.Column("revision", sa.Integer, primary_key=True),
    sa.Column("record", sa.JSON, nullable=False))
render_transforms = sa.Table("render_transforms_v1", metadata,
    sa.Column("project_id", sa.String(32), primary_key=True),
    sa.Column("revision", sa.Integer, primary_key=True),
    sa.Column("sequence_id", sa.String(32), primary_key=True),
    sa.Column("gameplay_rate", sa.String(3), nullable=False),
    sa.CheckConstraint("gameplay_rate IN ('5/4', '3/2', '2/1')"),
    sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]))
clip_rates = sa.Table("render_clip_rates_v1", metadata,
    sa.Column("project_id", sa.String(32), primary_key=True),
    sa.Column("revision", sa.Integer, primary_key=True),
    sa.Column("sequence_id", sa.String(32), primary_key=True),
    sa.Column("clip_rate", sa.String(3), nullable=False),
    sa.CheckConstraint("clip_rate IN ('5/4', '3/2', '2/1')"),
    sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]))
project_drafts = sa.Table("project_drafts", metadata,
    sa.Column("project_id", sa.String(32), primary_key=True),
    sa.Column("revision", sa.Integer, primary_key=True),
    sa.Column("save_id", sa.String(32), nullable=False),
    sa.Column("request_hash", sa.String(64), nullable=False),
    sa.Column("record", sa.JSON, nullable=False),
    sa.UniqueConstraint("project_id", "save_id"),
    sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]))
project_creation_keys = sa.Table("project_creation_keys", metadata,
    sa.Column("client_id", sa.String(128), primary_key=True),
    sa.Column("key", sa.String(128), primary_key=True),
    sa.Column("request_hash", sa.String(64), nullable=False),
    sa.Column("project_id", sa.ForeignKey("projects.id"), nullable=False))
assets = sa.Table("assets", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("storage_key", sa.Text, nullable=False, unique=True),
    sa.Column("record", sa.JSON, nullable=False))
revision_assets = sa.Table("revision_assets", metadata,
    sa.Column("project_id", sa.String(32), primary_key=True),
    sa.Column("revision", sa.Integer, primary_key=True),
    sa.Column("asset_id", sa.ForeignKey("assets.id"), primary_key=True),
    sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]))
jobs = sa.Table("jobs", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("project_id", sa.String(32), nullable=False),
    sa.Column("revision", sa.Integer, nullable=False),
    sa.Column("idempotency_key", sa.String(128), nullable=False),
    sa.Column("record", sa.JSON, nullable=False),
    sa.UniqueConstraint("project_id", "idempotency_key"),
    sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]))
clip_output_windows = sa.Table("clip_output_windows", metadata,
    sa.Column("job_id", sa.ForeignKey("jobs.id"), primary_key=True),
    sa.Column("policy_version", sa.Integer, nullable=False),
    sa.Column("mode", sa.String(8), nullable=False),
    sa.Column("window_seconds", sa.Integer, nullable=False),
    sa.Column("completed_us", sa.BigInteger),
    sa.Column("expires_us", sa.BigInteger),
    sa.CheckConstraint("mode IN ('dry-run', 'enforce') AND window_seconds > 0"),
    sa.CheckConstraint("(completed_us IS NULL AND expires_us IS NULL) OR "
                       "(completed_us IS NOT NULL AND expires_us IS NOT NULL AND "
                       "expires_us = completed_us + window_seconds * 1000000)"))

clip_output_links = sa.Table("clip_output_links", metadata,
    sa.Column("asset_id", sa.ForeignKey("assets.id"), primary_key=True),
    sa.Column("job_id", sa.ForeignKey("clip_output_windows.job_id"), primary_key=True),
    # An empty export ID denotes a direct job artifact.
    sa.Column("export_id", sa.String(32), primary_key=True))

# A finished clip the owner chose to post. Its own job makes the copy for Instagram.
clip_posts = sa.Table("clip_posts_v1", metadata,
    sa.Column("sequence", sa.ForeignKey("publishing_intake.sequence"), primary_key=True),
    sa.Column("job_id", sa.String(32), nullable=False, unique=True),
    sa.Column("source_job_id", sa.String(32), nullable=False),
    sa.Column("output_asset_id", sa.String(32), nullable=False),
    sa.Column("media_asset_id", sa.String(32), nullable=False),
    sa.Column("media_sha256", sa.String(64), nullable=False),
    sa.Column("clip_number", sa.Integer, nullable=False),
    sa.Column("title", sa.Text, nullable=False),
    # Which moment of which video it shows, to notice a repeat.
    sa.Column("video_id", sa.String(11), index=True),
    sa.Column("source_sha256", sa.String(64), index=True),
    sa.Column("start_us", sa.BigInteger),
    sa.Column("end_us", sa.BigInteger))

job_queue = sa.Table("job_queue", metadata,
    sa.Column("job_id", sa.ForeignKey("jobs.id"), primary_key=True),
    sa.Column("workflow", sa.String(32), nullable=False),
    sa.Column("payload", sa.JSON, nullable=False),
    sa.Column("results", sa.JSON, nullable=False),
    sa.Column("state", sa.String(16), nullable=False),
    sa.Column("enqueued_us", sa.BigInteger, nullable=False),
    sa.Column("worker_id", sa.String(32)),
    sa.Column("attempt_id", sa.String(32)),
    sa.Column("lease_expires_us", sa.BigInteger))
worker_slots = sa.Table("worker_slots", metadata,
    sa.Column("name", sa.String(32), primary_key=True),
    sa.Column("worker_id", sa.String(32), nullable=False),
    sa.Column("job_id", sa.ForeignKey("jobs.id"), nullable=False),
    sa.Column("attempt_id", sa.String(32), nullable=False),
    sa.Column("lease_expires_us", sa.BigInteger, nullable=False))
worker_heartbeats = sa.Table("worker_heartbeats", metadata,
    sa.Column("worker_id", sa.String(32), primary_key=True),
    sa.Column("heartbeat_us", sa.BigInteger, nullable=False),
    sa.Column("lease_expires_us", sa.BigInteger, nullable=False))
job_events = sa.Table("job_events", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("job_id", sa.ForeignKey("jobs.id"), nullable=False),
    sa.Column("record", sa.JSON, nullable=False))
submissions = sa.Table("submissions", metadata,
    sa.Column("client_id", sa.String(128), primary_key=True),
    sa.Column("scope", sa.String(32), primary_key=True),
    sa.Column("key", sa.String(128), primary_key=True),
    sa.Column("request_hash", sa.String(64), nullable=False),
    sa.Column("job_id", sa.ForeignKey("jobs.id"), nullable=False, unique=True))
job_admissions = sa.Table("job_admissions", metadata,
    sa.Column("job_id", sa.ForeignKey("jobs.id"), primary_key=True),
    sa.Column("client_id", sa.String(128), nullable=False),
    sa.Column("state", sa.String(16), nullable=False),
    sa.Column("created_us", sa.BigInteger, nullable=False),
    sa.Column("record", sa.JSON, nullable=False))
provider_calls = sa.Table("provider_calls", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("job_id", sa.ForeignKey("jobs.id"), nullable=False),
    sa.Column("attempt_id", sa.String(32), nullable=False),
    sa.Column("record", sa.JSON, nullable=False))
executions = sa.Table("executions", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("job_id", sa.ForeignKey("jobs.id"), unique=True),
    sa.Column("state", sa.String(16), nullable=False),
    sa.Column("deadline_us", sa.BigInteger, nullable=False),
    sa.Column("owner_id", sa.String(32)),
    sa.Column("lease_expires_us", sa.BigInteger),
    sa.Column("record", sa.JSON, nullable=False))
execution_paths = sa.Table("execution_paths", metadata,
    sa.Column("execution_id", sa.ForeignKey("executions.id"), primary_key=True),
    sa.Column("path", sa.Text, primary_key=True),
    sa.Column("directory", sa.Boolean, nullable=False))
resource_leases = sa.Table("resource_leases", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("execution_id", sa.ForeignKey("executions.id"), nullable=False),
    sa.Column("owner_id", sa.String(32), nullable=False),
    sa.Column("resource", sa.String(16), nullable=False),
    sa.Column("key", sa.String(128), nullable=False),
    sa.Column("capacity", sa.Integer, nullable=False),
    sa.Column("lease_expires_us", sa.BigInteger, nullable=False))
execution_calls = sa.Table("execution_calls", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("execution_id", sa.ForeignKey("executions.id"), nullable=False),
    sa.Column("record", sa.JSON, nullable=False))
exports = sa.Table("exports", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("project_id", sa.String(32), nullable=False),
    sa.Column("revision", sa.Integer, nullable=False),
    sa.Column("asset_id", sa.ForeignKey("assets.id"), nullable=False),
    sa.Column("record", sa.JSON, nullable=False),
    sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]))
aliases = sa.Table("artifact_aliases", metadata,
    sa.Column("kind", sa.String(16), primary_key=True),
    sa.Column("legacy_id", sa.String(64), primary_key=True),
    sa.Column("item", sa.Integer, primary_key=True),
    sa.Column("asset_id", sa.ForeignKey("assets.id"), nullable=False))
analysis_proxies = sa.Table("analysis_proxies", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("source_asset_id", sa.ForeignKey("assets.id"), nullable=False),
    sa.Column("proxy_asset_id", sa.ForeignKey("assets.id"), nullable=False),
    sa.Column("frame_map_asset_id", sa.ForeignKey("assets.id"), nullable=False),
    sa.Column("input_hash", sa.String(64), nullable=False),
    sa.Column("record", sa.JSON, nullable=False))
speech_analyses = sa.Table("speech_analyses", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("source_asset_id", sa.ForeignKey("assets.id"), nullable=False),
    sa.Column("proxy_id", sa.ForeignKey("analysis_proxies.id")),
    sa.Column("raw_response_asset_id", sa.ForeignKey("assets.id")),
    sa.Column("input_hash", sa.String(64), nullable=False),
    sa.Column("record", sa.JSON, nullable=False))
speech_analysis_chunks = sa.Table("speech_analysis_chunks", metadata,
    sa.Column("analysis_id", sa.ForeignKey("speech_analyses.id"), primary_key=True),
    sa.Column("chunk_id", sa.ForeignKey("speech_analyses.id"), primary_key=True),
    sa.Column("position", sa.Integer, nullable=False),
    sa.UniqueConstraint("analysis_id", "position"))
narrations = sa.Table("narrations", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("audio_asset_id", sa.ForeignKey("assets.id")),
    sa.Column("raw_timing_asset_id", sa.ForeignKey("assets.id")),
    sa.Column("input_hash", sa.String(64), nullable=False),
    sa.Column("record", sa.JSON, nullable=False))
artifact_cache = sa.Table("artifact_cache", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("namespace", sa.String(32), nullable=False),
    sa.Column("scope", sa.String(32), nullable=False),
    sa.Column("input_hash", sa.String(64), nullable=False),
    sa.Column("record_id", sa.String(32), nullable=False),
    sa.Column("record", sa.JSON, nullable=False),
    sa.UniqueConstraint("namespace", "scope", "input_hash", "record_id"))
artifact_cache_assets = sa.Table("artifact_cache_assets", metadata,
    sa.Column("cache_id", sa.ForeignKey("artifact_cache.id"), primary_key=True),
    sa.Column("asset_id", sa.ForeignKey("assets.id"), primary_key=True))
artifact_cache_rejections = sa.Table("artifact_cache_rejections", metadata,
    sa.Column("cache_id", sa.ForeignKey("artifact_cache.id"), primary_key=True),
    sa.Column("reason", sa.String(64), nullable=False),
    sa.Column("rejected_at", sa.String(40), nullable=False))
scene_assets = sa.Table("scene_assets", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("asset_id", sa.ForeignKey("assets.id"), nullable=False),
    sa.Column("input_hash", sa.String(64), nullable=False),
    sa.Column("record", sa.JSON, nullable=False))
retention_objects = sa.Table("retention_objects", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("storage_key", sa.Text, nullable=False, unique=True),
    sa.Column("asset_id", sa.ForeignKey("assets.id"), unique=True),
    sa.Column("execution_id", sa.ForeignKey("executions.id")),
    sa.Column("directory", sa.Boolean, nullable=False),
    sa.Column("state", sa.String(16), nullable=False),
    sa.Column("eligible_us", sa.BigInteger, nullable=False),
    sa.Column("expires_us", sa.BigInteger),
    sa.Column("prepared_us", sa.BigInteger),
    sa.Column("expired_us", sa.BigInteger),
    sa.Column("owner_id", sa.String(32)),
    sa.Column("lease_expires_us", sa.BigInteger),
    sa.Column("manifest", sa.JSON),
    sa.Column("error_code", sa.String(64)))
retention_events = sa.Table("retention_events", metadata,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
    sa.Column("object_id", sa.ForeignKey("retention_objects.id"), nullable=False),
    sa.Column("kind", sa.String(16), nullable=False),
    sa.Column("created_us", sa.BigInteger, nullable=False),
    sa.Column("code", sa.String(64)))
download_leases = sa.Table("download_leases", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("asset_id", sa.ForeignKey("assets.id"), nullable=False),
    sa.Column("created_us", sa.BigInteger, nullable=False),
    sa.Column("lease_expires_us", sa.BigInteger, nullable=False))

publishing_intents = sa.Table("publishing_intents", metadata,
    sa.Column("job_id", sa.ForeignKey("submissions.job_id"), primary_key=True),
    sa.Column("source_job_id", sa.ForeignKey("jobs.id")),
    sa.Column("request", sa.JSON, nullable=False),
    sa.Column("instruction", sa.JSON, nullable=False))
publishing_intake = sa.Table("publishing_intake", metadata,
    sa.Column("sequence", sa.Integer, primary_key=True),
    sa.Column("owner_id", sa.Text, nullable=False),
    sa.Column("project_id", sa.String(32), nullable=False),
    sa.Column("revision", sa.Integer, nullable=False),
    sa.Column("client_id", sa.String(128), nullable=False),
    sa.Column("key", sa.String(128), nullable=False),
    sa.Column("request_hash", sa.String(64), nullable=False),
    sa.Column("request", sa.JSON, nullable=False),
    sa.Column("state", sa.String(24), nullable=False),
    sa.Column("reason", sa.String(64)),
    sa.Column("accepted_us", sa.BigInteger, nullable=False),
    sa.Column("next_check_us", sa.BigInteger),
    sa.Column("checks", sa.Integer, nullable=False, server_default="0"),
    sa.Column("job_id", sa.ForeignKey("jobs.id"), unique=True),
    sa.ForeignKeyConstraint(["project_id", "revision"], ["revisions.project_id", "revisions.revision"]),
    sa.UniqueConstraint("owner_id", "project_id", "client_id", "key"),
    sqlite_autoincrement=True)
sa.Index("publishing_intake_waiting", publishing_intake.c.sequence,
         sqlite_where=publishing_intake.c.state.in_(("waiting", "waiting_storage", "waiting_capacity")))
instagram_queue_controls = sa.Table("instagram_queue_controls", metadata,
    sa.Column("sequence", sa.ForeignKey("publishing_intake.sequence"), primary_key=True),
    sa.Column("state", sa.String(12), nullable=False),
    sa.CheckConstraint("state IN ('paused', 'cancelled')"))
publishing_batches = sa.Table("publishing_batches", metadata,
    # A same-job retry gets a new batch only when it commits another render result.
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("job_id", sa.ForeignKey("publishing_intents.job_id"), nullable=False),
    sa.Column("ready_us", sa.BigInteger, nullable=False),
    sa.Column("expanded_us", sa.BigInteger),
    sa.Column("result_state", sa.String(16), nullable=False),
    sa.Column("failed_clip_numbers", sa.JSON, nullable=False),
    sa.Column("holds", sa.JSON, nullable=False))
sa.Index("publishing_pending_batches", publishing_batches.c.ready_us, publishing_batches.c.id,
         sqlite_where=publishing_batches.c.expanded_us.is_(None))
publishing_files = sa.Table("publishing_files", metadata,
    sa.Column("batch_id", sa.ForeignKey("publishing_batches.id"), primary_key=True),
    sa.Column("asset_id", sa.ForeignKey("assets.id"), primary_key=True),
    sa.Column("position", sa.Integer, nullable=False),
    sa.Column("clip_number", sa.Integer, nullable=False),
    sa.Column("sha256", sa.String(64), nullable=False),
    sa.Column("size_bytes", sa.BigInteger, nullable=False),
    sa.Column("is_draft", sa.Boolean, nullable=False),
    sa.Column("protected_until_us", sa.BigInteger),
    sa.UniqueConstraint("batch_id", "position"))
sa.Index("publishing_file_protection", publishing_files.c.protected_until_us, publishing_files.c.asset_id,
         sqlite_where=publishing_files.c.protected_until_us.is_not(None))
publishing_deliveries = sa.Table("publishing_deliveries", metadata,
    sa.Column("id", sa.String(64), primary_key=True),
    sa.Column("batch_id", sa.String(32), nullable=False),
    sa.Column("asset_id", sa.String(32), nullable=False),
    sa.Column("state", sa.String(24), nullable=False),
    sa.ForeignKeyConstraint(["batch_id", "asset_id"], ["publishing_files.batch_id", "publishing_files.asset_id"]))
publishing_reservations = sa.Table("publishing_reservations", metadata,
    sa.Column("delivery_id", sa.ForeignKey("publishing_deliveries.id"), primary_key=True),
    sa.Column("platform", sa.String(12), nullable=False),
    sa.Column("account_id", sa.String(128), nullable=False),
    sa.Column("sha256", sa.String(64), nullable=False),
    sa.Column("scheduled_us", sa.BigInteger, nullable=False),
    sa.Column("interval_minutes", sa.Integer, nullable=False),
    sa.Column("published_us", sa.BigInteger),
    sa.UniqueConstraint("platform", "account_id", "sha256"),
    sa.UniqueConstraint("platform", "account_id", "scheduled_us"))
publishing_attempts = sa.Table("publishing_attempts", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("delivery_id", sa.ForeignKey("publishing_deliveries.id"), nullable=False, index=True),
    sa.Column("started_us", sa.BigInteger, nullable=False),
    sa.Column("finished_us", sa.BigInteger),
    sa.Column("record", sa.JSON, nullable=False))

publishing_media = sa.Table("publishing_media", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("batch_id", sa.String(32), nullable=False),
    sa.Column("asset_id", sa.String(32), nullable=False),
    sa.Column("state", sa.String(16), nullable=False),
    sa.Column("claim_id", sa.String(32)),
    sa.Column("process_after_us", sa.BigInteger, nullable=False),
    sa.Column("retain_until_us", sa.BigInteger),
    sa.Column("error_code", sa.String(40)),
    sa.ForeignKeyConstraint(["batch_id", "asset_id"], ["publishing_files.batch_id", "publishing_files.asset_id"]),
    sa.UniqueConstraint("batch_id", "asset_id"))

publishing_transfers = sa.Table("publishing_transfers", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("media_id", sa.ForeignKey("publishing_media.id"), nullable=False, index=True),
    sa.Column("delivery_id", sa.ForeignKey("publishing_deliveries.id"), nullable=False),
    sa.Column("expires_us", sa.BigInteger, nullable=False))

publishing_control = sa.Table("publishing_control", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("paused", sa.Boolean, nullable=False))
publishing_dispatch = sa.Table("publishing_dispatch", metadata,
    sa.Column("delivery_id", sa.ForeignKey("publishing_deliveries.id"), primary_key=True),
    sa.Column("claim_id", sa.ForeignKey("publishing_attempts.id"), unique=True),
    sa.Column("worker_id", sa.String(32)),
    sa.Column("lease_expires_us", sa.BigInteger),
    sa.Column("operation_id", sa.String(32)),
    sa.Column("provider_operation_id", sa.String(128)),
    sa.Column("post_id", sa.String(128)),
    sa.Column("next_attempt_us", sa.BigInteger),
    sa.Column("retries", sa.Integer, nullable=False, server_default="0"),
    sa.Column("polls", sa.Integer, nullable=False, server_default="0"),
    sa.Column("error_code", sa.String(48)))

publishing_logins = sa.Table("publishing_logins", metadata,
    sa.Column("platform", sa.String(16), primary_key=True),
    sa.Column("state_hash", sa.String(64), nullable=False),
    sa.Column("session_hash", sa.String(64), nullable=False),
    sa.Column("redirect_uri", sa.Text, nullable=False),
    sa.Column("expires_us", sa.BigInteger, nullable=False),
    sa.Column("claimed", sa.Boolean, nullable=False))

publishing_accounts = sa.Table("publishing_accounts", metadata,
    sa.Column("platform", sa.String(16), primary_key=True),
    sa.Column("owner_id", sa.String(64), nullable=False),
    sa.Column("account_id", sa.String(128), nullable=False),
    sa.Column("display_name", sa.String(200), nullable=False),
    sa.Column("credentials", sa.LargeBinary, nullable=False),
    sa.Column("version", sa.String(32), nullable=False))

publishing_originals = sa.Table("publishing_originals", metadata,
    sa.Column("asset_id", sa.ForeignKey("assets.id"), primary_key=True),
    sa.Column("owner_id", sa.String(64), nullable=False),
    sa.Column("video_id", sa.String(11), unique=True),
    sa.Column("sha256", sa.String(64), nullable=False),
    sa.Column("authorized_us", sa.BigInteger, nullable=False))

publishing_metadata = sa.Table("publishing_metadata", metadata,
    sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_deliveries.id"), primary_key=True),
    sa.Column("approved_us", sa.BigInteger, nullable=False),
    sa.Column("record", sa.JSON, nullable=False))

publishing_edits = sa.Table("publishing_edits", metadata,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("delivery_id", sa.ForeignKey("publishing_metadata.delivery_id"), nullable=False),
    sa.Column("approved_us", sa.BigInteger, nullable=False),
    sa.Column("record", sa.JSON, nullable=False))
sa.Index("publishing_edit_history", publishing_edits.c.delivery_id, publishing_edits.c.id)

publishing_uploads = sa.Table("publishing_uploads", metadata,
    sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_metadata.delivery_id"), primary_key=True),
    sa.Column("session", sa.LargeBinary),
    sa.Column("video_id", sa.String(128)),
    sa.Column("ready", sa.Boolean, nullable=False, server_default=sa.false()))

publishing_reels = sa.Table("publishing_reels", metadata,
    sa.Column("id", sa.String(32), primary_key=True),
    sa.Column("delivery_id", sa.String(64), sa.ForeignKey("publishing_metadata.delivery_id"), nullable=False),
    sa.Column("created_us", sa.BigInteger, nullable=False),
    sa.Column("container_id", sa.String(128), unique=True),
    sa.Column("ready_us", sa.BigInteger),
    sa.Column("retired", sa.Boolean, nullable=False, server_default=sa.false()),
    sa.Column("media_id", sa.String(128), unique=True),
    sa.Column("permalink", sa.String(256)))
sa.Index("one_active_reel", publishing_reels.c.delivery_id, unique=True,
         sqlite_where=publishing_reels.c.retired.is_(False))

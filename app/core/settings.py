"""Read configuration without creating directories, clients or background work."""
from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path
import shutil
from typing import Mapping

from dotenv import dotenv_values

from app.domain.style_budget import LOCAL_PROFILE, S10_PROFILE, StyleTokenProfile

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"


def absolute_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else BACKEND_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    model_cache_dir: Path
    font_path: Path
    cookie_file: Path | None
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    cors_origins: tuple[str, ...] = ("http://127.0.0.1:5173", "http://localhost:5173")
    gemini_model: str = DEFAULT_GEMINI_MODEL
    transcription_model: str = "whisper-large-v3-turbo"
    image_model: str = "flux"
    import_max_bytes: int = 512 * 1024 * 1024
    youtube_max_bytes: int = 1024 * 1024 * 1024
    clip_source_full_hd_only: bool = False
    reuse_saved_youtube_sources: bool = False
    youtube_commons_fallback: bool = False
    # Links to recorded streams. False refuses new ones, and what is already here stays usable.
    twitch_links: bool = True
    kick_links: bool = True
    import_max_duration_seconds: int = 7200
    import_timeout_seconds: int = 600
    youtube_download_timeout_seconds: int = 2 * 60 * 60
    youtube_download_idle_seconds: int = 180
    youtube_validation_timeout_seconds: int = 2 * 60 * 60
    import_disk_reserve_bytes: int = 256 * 1024 * 1024
    import_concurrency: int = 2
    import_check: str = "light"
    reuse_file_checks: bool = True
    # Pieces of a YouTube video that are fetched at the same time.
    youtube_pieces: int = 1
    render_concurrency: int = 1
    shot_framing_enabled: bool = False
    clip_shot_crop: bool = True
    clip_fast_encode: bool = True
    clip_even_loudness: bool = True
    clip_dark_cuts: bool = True
    clip_still_people: bool = True
    clip_trim_subtitles: bool = True
    clip_captions_beside_faces: bool = True
    plan_added_seconds: bool = True
    join_shots: bool = True
    provider_concurrency: int = 2
    scene_concurrency: int = 3
    job_timeout_seconds: int = 30 * 60
    youtube_job_timeout_seconds: int = youtube_download_timeout_seconds + youtube_validation_timeout_seconds + job_timeout_seconds
    saved_youtube_job_min_seconds: int = 0
    job_max_bytes: int = 2 * 1024 * 1024 * 1024
    job_max_provider_calls: int = 256
    worker_poll_ms: int = 500
    worker_heartbeat_seconds: int = 5
    worker_lease_seconds: int = 120
    worker_recovery_limit: int = 3
    retention_enabled: bool = True
    clip_output_retention_mode: str = "off"
    expire_youtube_sources: bool = False
    instagram_queue_enabled: bool = False
    instagram_public_posting: bool = False
    retention_grace_seconds: int = 24 * 60 * 60
    retention_interval_seconds: int = 60
    retention_batch_size: int = 50
    failure_details_days: int = 14
    # Where results expire, how long the video of a job stays that stopped at a used-up limit or a lost login.
    stopped_job_keep_hours: int = 6
    # Parts of one video that are transcribed at the same time.
    transcription_requests: int = 2
    # Fetch the sound of a link first, and transcribe it while the picture is still on its way.
    transcribe_while_downloading: bool = True
    # Compare every moment that was found, and check only the winners. False compares at most 12, as before.
    clip_compare_all: bool = True
    # Tell the finder when each line starts, and complete a cut that is slightly too short.
    clip_line_times: bool = True
    # How many parts of a transcript ChatGPT reads at the same time.
    selection_requests: int = 2
    # Read uncertain passages of videos with Hindi once more as Hindi. False keeps the first reading, as before.
    hindi_second_reading: bool = True
    # Tell the finder which lines the transcription is unsure of.
    clip_doubtful_lines: bool = True
    # How long what a web search found about a video is reused. 0 searches for every job.
    keep_web_notes_days: int = 3
    # Groq's replies are used again when the same sound comes back within this many days. 0 keeps nothing.
    keep_transcripts_days: int = 30
    provider_retry_attempts: int = 3
    # The longest wait for a used-up ChatGPT or Groq limit. 0 ends the job at once, as before.
    chatgpt_wait_hours: int = 6
    check_chatgpt_login: bool = True
    provider_retry_base_ms: int = 1000
    provider_retry_max_delay_seconds: int = 30
    provider_retry_timeout_seconds: int = 180
    model_repair_attempts: int = 1
    local_max_pending_jobs: int = 16
    local_max_storage_bytes: int = 20 * 1024 * 1024 * 1024
    local_max_reserved_seconds: int = 12 * 60 * 60
    local_job_reserve_seconds: int = 30 * 60
    local_job_reserve_bytes: int = 512 * 1024 * 1024
    # Reserve space for what a job is about to do. False reserves the largest amount for every job, as before.
    reserve_by_work: bool = True
    post_finished_clips: bool = True
    name_projects_after_video: bool = True
    local_daily_job_limit: int = 0
    local_spend_limit_microunits: int = 0
    local_job_cost_reserve_microunits: int = 0
    local_currency: str = "USD"
    gemini_api_key: str = field(default="", repr=False)
    groq_api_key: str = field(default="", repr=False)
    pexels_api_key: str = field(default="", repr=False)
    pixabay_api_key: str = field(default="", repr=False)
    text_provider: str = "gemini"
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    openrouter_api_key: str = field(default="", repr=False)
    agentrouter_model: str = ""
    agentrouter_api_key: str = field(default="", repr=False)
    agentrouter_proxy: str = field(default="", repr=False)
    agentrouter_transport: str = "chat"
    codex_binary: str = "codex.exe" if os.name == "nt" else "codex"
    codex_model: str = "gpt-6-luna"
    single_pass_clips: bool = False
    whole_transcript_clips: bool = False
    style_clips: bool = False
    style_clip_context_tokens: int = 96 * 1024
    style_token_profile: StyleTokenProfile | None = None
    clip_evidence_annotations: bool = False
    clip_evidence_youtube_replay: bool = False
    clip_evidence_youtube_comments: bool = False
    clip_evidence_youtube_chat: bool = False

    @property
    def links_off(self) -> tuple[str, ...]:
        """The sites whose links this Clipr does not take."""
        return tuple(site for site, on in (("twitch", self.twitch_links), ("kick", self.kick_links)) if not on)

    @property
    def style_clips_enabled(self) -> bool:
        return self.style_clips

    @property
    def uses_codex_cli(self) -> bool:
        """The routes that can search the web and accept pictures."""
        return self.text_provider == "codex" or (self.text_provider == "agentrouter" and self.agentrouter_transport == "codex")

    @property
    def text_model(self) -> str:
        if self.text_provider == "codex":
            return self.codex_model
        if self.text_provider == "agentrouter":
            return self.agentrouter_model
        return self.openrouter_model if self.text_provider == "openrouter" else self.gemini_model

    def directory(self, name: str) -> Path:
        if name not in {"downloads", "clips", "shorts", "uploads", "tmp"}:
            raise ValueError("Unknown application storage directory")
        return self.data_dir / name


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if environ is None else environ
    # No cwd search and no mutation of os.environ. An empty value disables .env.
    env_file = env.get("CLIPR_ENV_FILE", str(BACKEND_ROOT / ".env"))
    values = dict(dotenv_values(absolute_path(env_file), interpolate=False)) if env_file else {}
    values.update(env)

    def value(key: str, default: str = "") -> str:
        return (values.get(key) or default).strip()

    def positive(key: str, default: int) -> int:
        result = int(value(key, str(default)))
        if result <= 0:
            raise ValueError(f"{key} must be a positive integer")
        return result

    def nonnegative(key: str, default: int = 0) -> int:
        result = int(value(key, str(default)))
        if result < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
        return result

    def bounded(key: str, default: int, minimum: int, maximum: int) -> int:
        result = int(value(key, str(default)))
        if not minimum <= result <= maximum:
            raise ValueError(f"{key} must be between {minimum} and {maximum}")
        return result

    def boolean(key: str, default: bool) -> bool:
        result = value(key, "true" if default else "false").lower()
        if result not in {"true", "false", "1", "0"}:
            raise ValueError(f"{key} must be true or false")
        return result in {"true", "1"}

    data_dir = absolute_path(value("CLIPR_DATA_DIR", ".data/development"))
    import_max_bytes = nonnegative("CLIPR_IMPORT_MAX_BYTES", Settings.import_max_bytes)
    import_timeout = positive("CLIPR_IMPORT_TIMEOUT_SECONDS", Settings.import_timeout_seconds)
    download_timeout = positive("CLIPR_YOUTUBE_DOWNLOAD_TIMEOUT_SECONDS",
        import_timeout if value("CLIPR_IMPORT_TIMEOUT_SECONDS") else Settings.youtube_download_timeout_seconds)
    validation_timeout = positive("CLIPR_YOUTUBE_VALIDATION_TIMEOUT_SECONDS", Settings.youtube_validation_timeout_seconds)
    job_timeout = positive("CLIPR_JOB_TIMEOUT_SECONDS", Settings.job_timeout_seconds)
    youtube_job_timeout = positive("CLIPR_YOUTUBE_JOB_TIMEOUT_SECONDS",
        job_timeout if value("CLIPR_JOB_TIMEOUT_SECONDS") else download_timeout + validation_timeout + job_timeout)
    text_provider = value("CLIPR_TEXT_PROVIDER", "gemini").lower()
    if text_provider not in {"agentrouter", "openrouter", "gemini", "codex"}:
        raise ValueError("CLIPR_TEXT_PROVIDER must be agentrouter, openrouter, gemini or codex")
    agentrouter_transport = value("CLIPR_AGENTROUTER_TRANSPORT", "chat").lower()
    if agentrouter_transport not in {"chat", "codex"}:
        raise ValueError("CLIPR_AGENTROUTER_TRANSPORT must be chat or codex")
    budget_profile = value("CLIPR_STYLE_CLIP_TOKEN_PROFILE", "legacy").lower()
    if budget_profile == "local":
        style_token_profile = StyleTokenProfile("local",
            positive("CLIPR_STYLE_CLIP_SHORT_INPUT_TOKENS", LOCAL_PROFILE.short_input_tokens),
            positive("CLIPR_STYLE_CLIP_SHORT_OUTPUT_TOKENS", LOCAL_PROFILE.short_output_tokens),
            positive("CLIPR_STYLE_CLIP_LONG_INPUT_TOKENS", LOCAL_PROFILE.long_input_tokens),
            positive("CLIPR_STYLE_CLIP_LONG_OUTPUT_TOKENS", LOCAL_PROFILE.long_output_tokens))
    elif budget_profile in {"s10", "legacy"}:
        style_token_profile = S10_PROFILE if budget_profile == "s10" else None
    else:
        raise ValueError("CLIPR_STYLE_CLIP_TOKEN_PROFILE must be legacy, s10 or local")
    import_check = value("CLIPR_IMPORT_CHECK", Settings.import_check).lower()
    if import_check not in {"light", "full"}:
        raise ValueError("CLIPR_IMPORT_CHECK must be light or full")
    origins = tuple(origin.strip().rstrip("/") for origin in value("CLIPR_CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173").split(",") if origin.strip())
    if "*" in origins:
        raise ValueError("CLIPR_CORS_ORIGINS must list explicit origins")
    worker_heartbeat = positive("CLIPR_WORKER_HEARTBEAT_SECONDS", 5)
    worker_lease = positive("CLIPR_WORKER_LEASE_SECONDS", 120)
    if worker_lease < 3 * worker_heartbeat:
        raise ValueError("CLIPR_WORKER_LEASE_SECONDS must be at least three heartbeat intervals")
    retry_base = bounded("CLIPR_PROVIDER_RETRY_BASE_MS", 1000, 1, 300_000)
    retry_delay = bounded("CLIPR_PROVIDER_RETRY_MAX_DELAY_SECONDS", 30, 1, 300)
    if retry_base > retry_delay * 1000:
        raise ValueError("CLIPR_PROVIDER_RETRY_BASE_MS must not exceed the maximum backoff")
    currency = value("CLIPR_LOCAL_CURRENCY", "USD")
    if len(currency) != 3 or not currency.isascii() or not currency.isalpha() or currency != currency.upper():
        raise ValueError("CLIPR_LOCAL_CURRENCY must be a three-letter uppercase currency code")
    # Deployment environment only. A local .env must never opt jobs in.
    output_mode = env.get("CLIPR_CLIP_OUTPUT_RETENTION_MODE", "off").strip().lower()
    if output_mode not in {"off", "dry-run", "enforce"}:
        raise ValueError("CLIPR_CLIP_OUTPUT_RETENTION_MODE must be off, dry-run or enforce")
    return Settings(
        clip_output_retention_mode=output_mode,
        expire_youtube_sources=env.get("CLIPR_EXPIRE_YOUTUBE_SOURCES", "").strip().lower() == "true",
        data_dir=data_dir,
        model_cache_dir=absolute_path(value("CLIPR_MODEL_CACHE_DIR", str(data_dir / "models"))),
        font_path=absolute_path(value("CLIPR_FONT_PATH", "fonts/BebasNeue.ttf")),
        cookie_file=absolute_path(value("CLIPR_COOKIE_FILE")) if value("CLIPR_COOKIE_FILE") else None,
        ffmpeg=value("CLIPR_FFMPEG", "ffmpeg"),
        ffprobe=value("CLIPR_FFPROBE", "ffprobe"),
        cors_origins=origins,
        text_provider=text_provider,
        codex_binary=value("CLIPR_CODEX_BINARY", Settings.codex_binary),
        codex_model=value("CLIPR_CODEX_MODEL", Settings.codex_model),
        single_pass_clips=boolean("CLIPR_SINGLE_PASS_CLIPS", False),
        whole_transcript_clips=boolean("CLIPR_WHOLE_TRANSCRIPT_CLIPS", False),
        style_clips=boolean("CLIPR_STYLE_CLIPS", False),
        style_clip_context_tokens=bounded("CLIPR_STYLE_CLIP_CONTEXT_TOKENS", Settings.style_clip_context_tokens, 16 * 1024, 2_000_000),
        style_token_profile=style_token_profile,
        instagram_queue_enabled=boolean("CLIPR_INSTAGRAM_QUEUE_ENABLED", False),
        instagram_public_posting=boolean("CLIPR_PUBLISHER_SEND_ENABLED", False),
        clip_evidence_annotations=boolean("CLIPR_CLIP_EVIDENCE_ANNOTATIONS", False),
        clip_evidence_youtube_replay=boolean("CLIPR_CLIP_EVIDENCE_YOUTUBE_REPLAY", False),
        clip_evidence_youtube_comments=boolean("CLIPR_CLIP_EVIDENCE_YOUTUBE_COMMENTS", False),
        clip_evidence_youtube_chat=boolean("CLIPR_CLIP_EVIDENCE_YOUTUBE_CHAT", False),
        openrouter_model=value("CLIPR_OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
        openrouter_api_key=value("OPENROUTER_API_KEY"),
        agentrouter_model=value("CLIPR_AGENTROUTER_MODEL"),
        agentrouter_api_key=value("AGENTROUTER_API_KEY"),
        agentrouter_proxy=value("CLIPR_AGENTROUTER_PROXY"),
        agentrouter_transport=agentrouter_transport,
        gemini_model=value("CLIPR_GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        transcription_model=value("CLIPR_TRANSCRIPTION_MODEL", "whisper-large-v3-turbo"),
        image_model=value("CLIPR_IMAGE_MODEL", "flux"),
        import_max_bytes=import_max_bytes,
        youtube_max_bytes=nonnegative("CLIPR_YOUTUBE_MAX_BYTES", import_max_bytes
                                      if value("CLIPR_IMPORT_MAX_BYTES") else Settings.youtube_max_bytes),
        clip_source_full_hd_only=boolean("CLIPR_CLIP_SOURCE_FULL_HD_ONLY", False),
        reuse_saved_youtube_sources=boolean("CLIPR_REUSE_SAVED_YOUTUBE_SOURCES", False),
        youtube_commons_fallback=boolean("CLIPR_YOUTUBE_COMMONS_FALLBACK", False),
        twitch_links=boolean("CLIPR_TWITCH_LINKS", Settings.twitch_links),
        kick_links=boolean("CLIPR_KICK_LINKS", Settings.kick_links),
        import_max_duration_seconds=nonnegative("CLIPR_IMPORT_MAX_DURATION_SECONDS", Settings.import_max_duration_seconds),
        import_timeout_seconds=import_timeout, youtube_download_timeout_seconds=download_timeout,
        youtube_download_idle_seconds=positive("CLIPR_YOUTUBE_DOWNLOAD_IDLE_SECONDS", Settings.youtube_download_idle_seconds),
        youtube_validation_timeout_seconds=validation_timeout,
        import_disk_reserve_bytes=positive("CLIPR_IMPORT_DISK_RESERVE_BYTES", 256 * 1024 * 1024),
        import_concurrency=positive("CLIPR_IMPORT_CONCURRENCY", 2),
        import_check=import_check,
        reuse_file_checks=boolean("CLIPR_REUSE_FILE_CHECKS", Settings.reuse_file_checks),
        youtube_pieces=bounded("CLIPR_YOUTUBE_PIECES", Settings.youtube_pieces, 1, 8),
        render_concurrency=positive("CLIPR_RENDER_CONCURRENCY", 1),
        shot_framing_enabled=boolean("CLIPR_SHOT_FRAMING_ENABLED", False),
        clip_shot_crop=boolean("CLIPR_CLIP_SHOT_CROP", True),
        clip_fast_encode=boolean("CLIPR_CLIP_FAST_ENCODE", True),
        clip_even_loudness=boolean("CLIPR_CLIP_EVEN_LOUDNESS", True),
        clip_dark_cuts=boolean("CLIPR_CLIP_DARK_CUTS", True),
        clip_still_people=boolean("CLIPR_CLIP_STILL_PEOPLE", True),
        clip_trim_subtitles=boolean("CLIPR_CLIP_TRIM_SUBTITLES", True),
        clip_captions_beside_faces=boolean("CLIPR_CLIP_CAPTIONS_BESIDE_FACES", True),
        plan_added_seconds=boolean("CLIPR_PLAN_ADDED_SECONDS", True),
        join_shots=boolean("CLIPR_JOIN_SHOTS", True),
        provider_concurrency=positive("CLIPR_PROVIDER_CONCURRENCY", 2),
        scene_concurrency=positive("CLIPR_SCENE_CONCURRENCY", 3),
        job_timeout_seconds=job_timeout,
        youtube_job_timeout_seconds=youtube_job_timeout,
        saved_youtube_job_min_seconds=nonnegative("CLIPR_SAVED_YOUTUBE_JOB_MIN_SECONDS"),
        job_max_bytes=nonnegative("CLIPR_JOB_MAX_BYTES", Settings.job_max_bytes),
        job_max_provider_calls=positive("CLIPR_JOB_MAX_PROVIDER_CALLS", 256),
        worker_poll_ms=positive("CLIPR_WORKER_POLL_MS", 500),
        worker_heartbeat_seconds=worker_heartbeat,
        worker_lease_seconds=worker_lease,
        worker_recovery_limit=positive("CLIPR_WORKER_RECOVERY_LIMIT", 3),
        retention_enabled=boolean("CLIPR_RETENTION_ENABLED", True),
        retention_grace_seconds=positive("CLIPR_RETENTION_GRACE_SECONDS", 24 * 60 * 60),
        retention_interval_seconds=positive("CLIPR_RETENTION_INTERVAL_SECONDS", 60),
        retention_batch_size=bounded("CLIPR_RETENTION_BATCH_SIZE", 50, 1, 500),
        failure_details_days=bounded("CLIPR_FAILURE_DETAILS_DAYS", Settings.failure_details_days, 0, 90),
        stopped_job_keep_hours=bounded("CLIPR_STOPPED_JOB_KEEP_HOURS", Settings.stopped_job_keep_hours, 0, 48),
        chatgpt_wait_hours=bounded("CLIPR_CHATGPT_WAIT_HOURS", Settings.chatgpt_wait_hours, 0, 168),
        check_chatgpt_login=boolean("CLIPR_CHECK_CHATGPT_LOGIN", Settings.check_chatgpt_login),
        clip_compare_all=boolean("CLIPR_CLIP_COMPARE_ALL", Settings.clip_compare_all),
        clip_line_times=boolean("CLIPR_CLIP_LINE_TIMES", Settings.clip_line_times),
        hindi_second_reading=boolean("CLIPR_HINDI_SECOND_READING", Settings.hindi_second_reading),
        clip_doubtful_lines=boolean("CLIPR_CLIP_DOUBTFUL_LINES", Settings.clip_doubtful_lines),
        selection_requests=bounded("CLIPR_SELECTION_REQUESTS", Settings.selection_requests, 1, 2),
        keep_web_notes_days=bounded("CLIPR_KEEP_WEB_NOTES_DAYS", Settings.keep_web_notes_days, 0, 30),
        transcribe_while_downloading=boolean("CLIPR_TRANSCRIBE_WHILE_DOWNLOADING", Settings.transcribe_while_downloading),
        transcription_requests=bounded("CLIPR_TRANSCRIPTION_REQUESTS", Settings.transcription_requests, 1, 4),
        keep_transcripts_days=bounded("CLIPR_KEEP_TRANSCRIPTS_DAYS", Settings.keep_transcripts_days, 0, 90),
        provider_retry_attempts=bounded("CLIPR_PROVIDER_RETRY_ATTEMPTS", 3, 1, 5),
        provider_retry_base_ms=retry_base,
        provider_retry_max_delay_seconds=retry_delay,
        provider_retry_timeout_seconds=bounded("CLIPR_PROVIDER_RETRY_TIMEOUT_SECONDS", 180, 1, 1800),
        model_repair_attempts=bounded("CLIPR_MODEL_REPAIR_ATTEMPTS", 1, 0, 2),
        local_max_pending_jobs=positive("CLIPR_LOCAL_MAX_PENDING_JOBS", 16),
        local_max_storage_bytes=nonnegative("CLIPR_LOCAL_MAX_STORAGE_BYTES", Settings.local_max_storage_bytes),
        local_max_reserved_seconds=positive("CLIPR_LOCAL_MAX_RESERVED_SECONDS", 12 * 60 * 60),
        local_job_reserve_seconds=positive("CLIPR_LOCAL_JOB_RESERVE_SECONDS", 30 * 60),
        local_job_reserve_bytes=positive("CLIPR_LOCAL_JOB_RESERVE_BYTES", 512 * 1024 * 1024),
        post_finished_clips=boolean("CLIPR_POST_FINISHED_CLIPS", Settings.post_finished_clips),
        name_projects_after_video=boolean("CLIPR_NAME_PROJECTS_AFTER_VIDEO", Settings.name_projects_after_video),
        reserve_by_work=boolean("CLIPR_RESERVE_BY_WORK", Settings.reserve_by_work),
        local_daily_job_limit=nonnegative("CLIPR_LOCAL_DAILY_JOB_LIMIT"),
        local_spend_limit_microunits=nonnegative("CLIPR_LOCAL_SPEND_LIMIT_MICROUNITS"),
        local_job_cost_reserve_microunits=nonnegative("CLIPR_LOCAL_JOB_COST_RESERVE_MICROUNITS"),
        local_currency=currency,
        gemini_api_key=value("GEMINI_API_KEY"), groq_api_key=value("GROQ_API_KEY"),
        pexels_api_key=value("PEXELS_API_KEY"), pixabay_api_key=value("PIXABAY_API_KEY"),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


def media_binary(name: str, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    if name not in {"ffmpeg", "ffprobe"}:
        raise ValueError("Unknown media binary")
    configured = getattr(settings, name)
    if "/" in configured or "\\" in configured or Path(configured).is_absolute():
        path = absolute_path(configured)
        found = str(path) if path.is_file() else None
    else:
        found = shutil.which(configured)
    if not found:
        raise FileNotFoundError(f"{name} is unavailable; set CLIPR_{name.upper()} to its executable path")
    return str(Path(found).resolve())


def initialize_storage(settings: Settings) -> None:
    """Explicit startup; only the separate worker runs retention."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("downloads", "clips", "shorts", "uploads", "tmp"):
        settings.directory(name).mkdir(parents=True, exist_ok=True)
    settings.model_cache_dir.mkdir(parents=True, exist_ok=True)

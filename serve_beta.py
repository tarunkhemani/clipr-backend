"""Start the isolated public web service and its durable worker on one host."""
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parent


def configure():
    # The public service reads only variables supplied by its operator.
    os.environ["CLIPR_ENV_FILE"] = ""
    os.environ.setdefault("CLIPR_DATA_DIR", str(ROOT / ".data" / "public-beta"))
    data = Path(os.environ["CLIPR_DATA_DIR"])
    if not data.is_absolute() or data.resolve().is_relative_to((ROOT / ".data" / "development").resolve()):
        raise ValueError("Set CLIPR_DATA_DIR to a dedicated absolute public storage path.")
    os.environ["CLIPR_SINGLE_PASS_CLIPS"] = "true"
    os.environ["CLIPR_WHOLE_TRANSCRIPT_CLIPS"] = "false"
    os.environ["CLIPR_SHOT_FRAMING_ENABLED"] = "false"
    os.environ.setdefault("CLIPR_TEXT_PROVIDER", "openrouter")
    os.environ.setdefault("CLIPR_LOCAL_DAILY_JOB_LIMIT", "24")
    os.environ.setdefault("CLIPR_LOCAL_MAX_PENDING_JOBS", "4")
    from app.core.settings import get_settings, initialize_storage
    from app.storage.database import Database

    settings = get_settings()
    provider_key = {"openrouter": settings.openrouter_api_key, "gemini": settings.gemini_api_key}.get(settings.text_provider)
    if not settings.groq_api_key or not provider_key:
        raise ValueError("Configure GROQ_API_KEY and a deployment OpenRouter or Gemini API key for public clipping.")
    if not settings.local_daily_job_limit:
        raise ValueError("Set a positive CLIPR_LOCAL_DAILY_JOB_LIMIT for the public queue.")
    initialize_storage(settings)
    db = Database(settings.data_dir)
    try:
        db.upgrade()
    finally:
        db.close()
    return settings


def main():
    settings = configure()
    from app.beta.site import create_app
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    per_visitor = int(os.getenv("CLIPR_BETA_DAILY_VISITOR", "3"))
    per_network = int(os.getenv("CLIPR_BETA_DAILY_NETWORK", "12"))
    if min(per_visitor, per_network) < 1:
        raise ValueError("Beta daily allowances must be positive.")
    app = create_app(settings, per_visitor=per_visitor, per_network=per_network)
    server = uvicorn.Server(uvicorn.Config(app, host=os.getenv("CLIPR_BETA_BIND", "127.0.0.1"), port=port,
        proxy_headers=True, forwarded_allow_ips=os.getenv("FORWARDED_ALLOW_IPS", "127.0.0.1"),
        access_log=False, limit_concurrency=64, timeout_graceful_shutdown=15))
    worker = subprocess.Popen([sys.executable, "-B", str(ROOT / "worker.py")], cwd=ROOT)

    def watch_worker():
        worker.wait()
        server.should_exit = True

    threading.Thread(target=watch_worker, daemon=True).start()
    try:
        server.run()
        if worker.poll() is not None:
            raise SystemExit("The public clipping worker stopped.")
    finally:
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


if __name__ == "__main__":
    main()

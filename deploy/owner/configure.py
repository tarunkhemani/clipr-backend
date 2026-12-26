"""Render the personal workspace configuration from encrypted parameters."""
from base64 import urlsafe_b64encode
import os
from pathlib import Path
import re
import secrets
import subprocess

import boto3


def main():
    os.umask(0o077)
    store = boto3.client("ssm", region_name="ap-south-1")

    def parameter(name):
        value = store.get_parameter(Name=f"/freeclip/owner/{name}", WithDecryption=True)["Parameter"]["Value"]
        if not value or len(value.splitlines()) != 1 or value != value.strip():
            raise ValueError(f"Invalid {name} parameter")
        return value

    def write(path, contents):
        staged = path.with_name(path.name + ".new")
        staged.write_text(contents, encoding="utf-8")
        staged.replace(path)

    directory = Path("/etc/freeclip")
    gateway = directory / "gateway"
    gateway.mkdir(parents=True, exist_ok=True)
    provider = os.environ.get("FREECLIP_TEXT_PROVIDER", "codex")
    if provider == "agentrouter":
        text_config = ["CLIPR_TEXT_PROVIDER=agentrouter", "CLIPR_AGENTROUTER_TRANSPORT=codex",
                       "CLIPR_AGENTROUTER_MODEL=deepseek-v4.1-flash", "AGENTROUTER_API_KEY=" + parameter("agentrouter")]
        proxy_file = os.environ.get("FREECLIP_AGENTROUTER_PROXY_FILE")
        if proxy_file:
            proxy = Path(proxy_file).read_text(encoding="utf-8").strip()
            if not proxy.startswith("http://") or len(proxy.splitlines()) != 1:
                raise ValueError("Invalid AgentRouter proxy configuration")
            text_config.append("CLIPR_AGENTROUTER_PROXY=" + proxy)
    elif provider == "codex":
        text_config = ["CLIPR_TEXT_PROVIDER=codex", "CLIPR_CODEX_MODEL=gpt-6-luna"]
    else:
        raise ValueError("FREECLIP_TEXT_PROVIDER must be codex or agentrouter")
    password = parameter("site-password")
    hashed = subprocess.run(["htpasswd", "-niBC", "12", "owner"], input=password + "\n",
                            text=True, capture_output=True, check=True).stdout.strip().split(":", 1)[1]
    session_env = directory / "owner-session.env"
    if not session_env.exists():
        write(session_env, "\n".join([
            "CLIPR_OWNER_ORIGIN=https://freeclip.studio",
            "CLIPR_OWNER_GATEWAY_TOKEN=" + secrets.token_urlsafe(32),
            "CLIPR_OWNER_SESSION_KEY=" + urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii"), "",
        ]))
    session_settings = dict(line.split("=", 1) for line in session_env.read_text(encoding="utf-8").splitlines())
    gateway_token = session_settings.get("CLIPR_OWNER_GATEWAY_TOKEN", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", gateway_token):
        raise ValueError("Invalid owner gateway token in owner-session.env")
    template = Path(__file__).with_name("Caddyfile").read_text(encoding="utf-8")
    write(gateway / "Caddyfile", template.replace("__OWNER_HASH__", hashed)
          .replace("__OWNER_GATEWAY_TOKEN__", gateway_token))
    write(directory / "workspace.env", "\n".join([
        "CLIPR_DATA_DIR=/data", *text_config, "CLIPR_PROVIDER_RETRY_TIMEOUT_SECONDS=600",
        "CLIPR_SINGLE_PASS_CLIPS=true",
        "CLIPR_STYLE_CLIPS=true", "CLIPR_CLIP_SOURCE_FULL_HD_ONLY=true",
        "CLIPR_IMPORT_MAX_DURATION_SECONDS=10800",
        "CLIPR_YOUTUBE_DOWNLOAD_TIMEOUT_SECONDS=10800",
        "CLIPR_YOUTUBE_VALIDATION_TIMEOUT_SECONDS=10800",
        # Allow 6 GiB of source tracks, their merged copy and 1 GiB of working space.
        "CLIPR_YOUTUBE_MAX_BYTES=6442450944", "CLIPR_JOB_MAX_BYTES=13958643712",
        "CLIPR_CLIP_OUTPUT_RETENTION_MODE=enforce",
        "CLIPR_EXPIRE_YOUTUBE_SOURCES=true",
        "CLIPR_CLIP_EVIDENCE_YOUTUBE_COMMENTS=true", "CLIPR_CLIP_EVIDENCE_YOUTUBE_REPLAY=true",
        "CLIPR_CORS_ORIGINS=https://freeclip.studio",
        "CLIPR_REUSE_SAVED_YOUTUBE_SOURCES=true",
        "CLIPR_YOUTUBE_COMMONS_FALLBACK=true",
        "CLIPR_SAVED_YOUTUBE_JOB_MIN_SECONDS=16200",
        "GROQ_API_KEY=" + parameter("groq"), "",
    ]))


if __name__ == "__main__":
    main()

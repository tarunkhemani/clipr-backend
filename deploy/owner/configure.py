"""Render the personal workspace configuration from encrypted parameters."""
from base64 import urlsafe_b64encode
import os
from pathlib import Path
import re
import secrets
import subprocess

DEFAULT_CODEX_MODEL = "gpt-6-luna"


def read_settings(path):
    if not path.is_file():
        return {}
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines()
                if "=" in line and not line.startswith("#"))


def workspace_settings(previous, environment, parameter):
    """The settings of the API and the worker. What was changed on the server stays, unless release.env says otherwise."""
    provider = environment.get("FREECLIP_TEXT_PROVIDER") or previous.get("CLIPR_TEXT_PROVIDER") or "codex"
    if provider == "agentrouter":
        text = {"CLIPR_AGENTROUTER_TRANSPORT": "codex", "CLIPR_AGENTROUTER_MODEL": "deepseek-v4.1-flash",
                "AGENTROUTER_API_KEY": parameter("agentrouter")}
        proxy_file = environment.get("FREECLIP_AGENTROUTER_PROXY_FILE")
        if proxy_file:
            proxy = Path(proxy_file).read_text(encoding="utf-8").strip()
            if not proxy.startswith("http://") or len(proxy.splitlines()) != 1:
                raise ValueError("Invalid AgentRouter proxy configuration")
            text["CLIPR_AGENTROUTER_PROXY"] = proxy
    elif provider == "codex":
        text = {"CLIPR_CODEX_MODEL": environment.get("FREECLIP_CODEX_MODEL") or previous.get("CLIPR_CODEX_MODEL")
                or DEFAULT_CODEX_MODEL}
    else:
        raise ValueError("FREECLIP_TEXT_PROVIDER must be codex or agentrouter")
    fixed = {
        "CLIPR_DATA_DIR": "/data", "CLIPR_TEXT_PROVIDER": provider, **text, "GROQ_API_KEY": parameter("groq"),
        "CLIPR_CORS_ORIGINS": "https://freeclip.studio",
    }
    chosen = {
        "CLIPR_PROVIDER_RETRY_TIMEOUT_SECONDS": "600",
        "CLIPR_SINGLE_PASS_CLIPS": "true",
        "CLIPR_STYLE_CLIPS": "true", "CLIPR_CLIP_SOURCE_FULL_HD_ONLY": "true",
        "CLIPR_IMPORT_MAX_DURATION_SECONDS": "10800",
        "CLIPR_YOUTUBE_DOWNLOAD_TIMEOUT_SECONDS": "10800",
        "CLIPR_YOUTUBE_VALIDATION_TIMEOUT_SECONDS": "10800",
        # Allow 6 GiB of source tracks, their merged copy and 1 GiB of working space.
        "CLIPR_YOUTUBE_MAX_BYTES": "6442450944", "CLIPR_JOB_MAX_BYTES": "13958643712",
        "CLIPR_CLIP_OUTPUT_RETENTION_MODE": "enforce",
        "CLIPR_EXPIRE_YOUTUBE_SOURCES": "true",
        "CLIPR_CLIP_EVIDENCE_YOUTUBE_COMMENTS": "true", "CLIPR_CLIP_EVIDENCE_YOUTUBE_REPLAY": "true",
        "CLIPR_REUSE_SAVED_YOUTUBE_SOURCES": "true",
        "CLIPR_YOUTUBE_COMMONS_FALLBACK": "true",
        "CLIPR_SAVED_YOUTUBE_JOB_MIN_SECONDS": "16200",
    }
    providers = {"CLIPR_AGENTROUTER_TRANSPORT", "CLIPR_AGENTROUTER_MODEL", "AGENTROUTER_API_KEY", "CLIPR_AGENTROUTER_PROXY",
                 "CLIPR_CODEX_MODEL"}
    kept = {key: value for key, value in previous.items() if key not in providers}
    return {**chosen, **kept, **fixed}


def main():
    import boto3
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
    path = directory / "workspace.env"
    settings = workspace_settings(read_settings(path), os.environ, parameter)
    write(path, "".join(f"{key}={value}\n" for key, value in settings.items()))


if __name__ == "__main__":
    main()

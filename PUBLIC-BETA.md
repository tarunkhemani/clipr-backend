# Public YouTube clipping beta

Public release is on hold. The local beta accepts a YouTube link and offers **Clip only** or **With looping gameplay**, plus **With captions** or **Without captions**. The gameplay layout places the source in the upper 1080 × 1152 panel and a choice of GTA or Subway Surfers gameplay in the lower 1080 × 768 panel. Both layouts keep the source audio. Each finished clip has its own controls for adding or removing captions and gameplay. Its player and MP4 download update when the edit is ready. [Stock footage and creator credit](app/media/arcade/README.md)

The public entry point serves the page, API, and authorized media on the same origin. It starts one worker and uses its own SQLite database and media directory. The browser receives a signed, HttpOnly, Secure cookie. Its job history, cancellation, streaming and downloads require that cookie. Clearing it loses browser access. The cookie lasts 30 days. Stored media follows the worker's reference-based retention rules and the configured disk limit. Cookie expiry does not delete a project.

## Hosting

Use one always-on Linux service with HTTPS at the host's ingress and a persistent local disk mounted at `/data`, writable by UID 10001. Build from the backend repository root using the supplied Dockerfile. The web process and worker need the same volume. Configure the host's readiness check as `/healthz`. The image listens on the host's `PORT` or port 8000. If the worker exits, the service exits so the host can restart both.

1. Add a dedicated `GROQ_API_KEY` for transcription and an `OPENROUTER_API_KEY` for dialogue selection to the host's secret settings. Alternatively, set `CLIPR_TEXT_PROVIDER=gemini` and provide `GEMINI_API_KEY`. Set `CLIPR_OPENROUTER_MODEL` or `CLIPR_GEMINI_MODEL` to the model available to that account. The personal development checkpoint used a different model through the local Codex CLI. Verify the hosted model's picks on a real video.
2. Configure the volume and host spending alerts or limits for the authorized budget. The initial defaults allow 3 jobs per browser and 12 per originating network per UTC day, 24 jobs across the service per UTC day and 4 queued or running at once. Override these via `CLIPR_BETA_DAILY_VISITOR`, `CLIPR_BETA_DAILY_NETWORK`, `CLIPR_LOCAL_DAILY_JOB_LIMIT` and `CLIPR_LOCAL_MAX_PENDING_JOBS`. The global cap applies across new cookies. Job caps control usage counts. Provider pricing, compute time, storage and egress determine costs.
3. Configure trusted ingress proxy addresses with `FORWARDED_ALLOW_IPS` when the host supplies verified client IP forwarding. The app uses the connection's resolved address when it issues a browser cookie. Behind an unconfigured proxy, visitors can share its network allowance. Use the host's trusted ingress documentation before setting this value.
4. When hosting resumes, deploy the backend image with its default command. Confirm `/healthz` returns HTTP 200 through the public HTTPS hostname. Submit a permitted YouTube clip on the host, confirm download, transcription and model selection, and inspect the gameplay and sound in the MP4. Use a fresh browser profile to verify the first profile's files and job data stay private. Datacenter YouTube access and provider quota need a check from the chosen host.
5. Back up the entire stopped service volume, including `clipr.sqlite3`, adjacent WAL files if present, media, and `beta-session.key`. Restore it to a separate private instance before relying on the backup. Monitor free space and queued jobs. The default storage admission ceiling is 20 GiB. Set `CLIPR_LOCAL_MAX_STORAGE_BYTES` below actual volume capacity.

The public launcher reads deployment environment variables. The Docker context excludes local credentials, development media, Git history and cookie files. Its public endpoints accept YouTube links, return the visitor's jobs, and stream that visitor's generated MP4s. The full workspace editor and development API have separate entry points.

## Build

From the backend directory:

```sh
docker build --tag clipr-public-beta:local .
```

Use a host volume, its HTTPS proxy and its secret settings to run that image. For local startup use `python serve_beta.py` from this directory with deployment provider variables set. Its default bind address outside the container is loopback.

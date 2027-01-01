# Freeclip personal workspace

## Release workflow

Follow **Local → Testing → GitHub → AWS → Live verification**. Test the local changes and verify the published GitHub revision before deploying it. Provision secrets separately.

[install.sh](install.sh) is the one script for a new server, a release, a rebuild and going back. Copy this folder to the server, then run it there.

| Command | What it does |
|---|---|
| `sudo bash install.sh --check` | Shows the running release, the free space and whether Clipr is idle. Changes nothing |
| `sudo bash install.sh <backend> <frontend> --build` | Builds the release. The site keeps running |
| `sudo bash install.sh <backend> <frontend>` | Builds, copies the database, switches, checks, and removes releases older than the previous one |
| `sudo bash install.sh --back` | Returns to the previous release and its settings. Read "Going back" first |

It refuses to switch while a job, a download or a Reel is under way, or a Reel is due within 15 minutes. If the new version does not start, the previous one is started again. At the end the worker asks ChatGPT one tiny question, because ChatGPT can stop offering a model.

**Settings of this server** belong in the root-only `/etc/freeclip/release.env`. The installer creates it from what is running.

| Setting | Meaning |
|---|---|
| `FREECLIP_PUBLISHER_SEND_ENABLED` | `true` lets Instagram posts go out. Kept from the running server |
| `FREECLIP_CODEX_MODEL` | The ChatGPT model. Without it the server keeps the model it uses, and a new server gets `gpt-6-luna` |
| `FREECLIP_WORKER_MEMORY` | Memory limit of the worker, `5g` by default |
| `FREECLIP_TEXT_PROVIDER` | `codex` or `agentrouter` |

Any other `CLIPR_` setting changed by hand in `/etc/freeclip/workspace.env` stays as well.

**Once a month** run the installer again with the same two commits. It fetches the current system and FFmpeg fixes. yt-dlp and Codex have fixed versions in `pyproject.toml` and [Dockerfile](Dockerfile), so they need a release of their own.

**Going back.** The database copy of each release is in `/var/lib/freeclip/releases`. An earlier version cannot open everything that a later one has saved. The release notes say what is affected. The installer does not put the old database back, because that would lose newer projects. When the previous version does not know clips posted by hand, going back is refused while one still waits in the Instagram queue. Drafts that name a spoken language are saved again without it, because that version could not open them.

A version from before parts of videos could not open a draft with a start and end, so they move into its link (`#t=7200-14400`). That version then ignores them and uses the whole video. It refuses Twitch and Kick links and never deletes downloads from there. To avoid leftovers, wait 20 minutes after the last such job before going back. Otherwise they stay until the newer version runs again.

The version of 1 January 2027 (`02e9759`) and older ones cannot read queued links to streams, to parts of videos or with captions by Clipr. One of them would stop its whole posting queue, also when it is finished. So going back is refused while such a link waits or has posts to come: let them go out or cancel them on the queue page. Finished and cancelled ones are hidden, and appear again when the newer version starts. Whole YouTube links with typed captions, and clips posted by hand, go on as before.

The second version of 1 January 2027 (`4a4bb70`) reads all of these, but not a link whose captions by Clipr get your hashtags. The same rule holds for those links only: going back is refused while one waits or has posts to come, and finished ones are hidden until the newer version starts. Hashtags below captions that you typed, or below a clip posted by hand, are part of the text and change nothing.

## Twitch and Kick

Each has its own switch. To turn one off, put `CLIPR_TWITCH_LINKS=false` or `CLIPR_KICK_LINKS=false` into `/etc/freeclip/workspace.env` and run the installer again with the same two commits. New links to that site are then refused, and the page no longer names it. Saved projects, clips and downloads stay usable.

A site may treat a server differently from a PC at home. This takes one minute of video from YouTube, Twitch and Kick, and deletes it again. It can run before a release, after `install.sh <backend> <frontend> --build`, while the site keeps running. It starts no job and uses no ChatGPT or Groq.

```sh
cookies=(); sudo test -s /var/lib/freeclip/youtube/session.txt && cookies=(-e CLIPR_COOKIE_FILE=/run/freeclip-youtube/session.txt -v /var/lib/freeclip/youtube:/run/freeclip-youtube:ro)
sudo docker run --rm --init --cap-drop ALL --security-opt no-new-privileges --memory 2g "${cookies[@]}" freeclip-owner:<backend> python -B -m tools.check_downloads
```

Each line says `"ok": true`, or names the refusal. `"browser_imitation": true` must be in the first line, because Kick needs it. Recordings disappear, those of Kick after about 30 days. Then add other links at the end, such as `https://kick.com/CHANNEL/videos/ID#t=600-660`, with the times in seconds.

## Backups and alerts

Both are off until they are set up once. They need [safety.yml](safety.yml), a small CloudFormation stack with a private bucket, an email topic and one alarm.

1. On your own PC, make the key pair. Keep `backup-key.pem` in your password manager and nowhere on the server. **Without it no backup can be opened.**

   ```sh
   openssl req -x509 -newkey rsa:3072 -nodes -days 3650 -subj "/CN=Freeclip backup" -keyout backup-key.pem -out backup-certificate.pem
   ```

2. Create the stack in Mumbai with the name of the server's role and your email address. Confirm the email that AWS sends.
3. Put the certificate at `/etc/freeclip/backup-certificate.pem`. Write `/etc/freeclip/safety.env`, root only, with `FREECLIP_BACKUP_BUCKET` and `FREECLIP_ALERT_TOPIC` from the outputs of the stack.
4. Run the installer again, then `sudo systemctl start freeclip-backup.service freeclip-watch.service`, and read `journalctl -u freeclip-backup -u freeclip-watch`.
5. Once a week, run [fetch-backup.ps1](fetch-backup.ps1) on your PC, for example from the Windows Task Scheduler. It keeps twelve encrypted copies outside AWS.
6. **Practise a restore once:** `python backup.py restore <file> backup-key.pem <empty folder>`. It needs Python 3.12 and OpenSSL 3, and checks the database.

A backup holds the database and the `.env` files of `/etc/freeclip`, with the key for the saved Instagram connection. Videos you uploaded, and the ChatGPT and YouTube sign-ins, are not in it.

[watch.py](watch.py) looks every five minutes at the API, the worker, the publisher, the gateway, the free space, the age of the backup, sign-ins that jobs stopped at, and Reels that are late, refused or waiting for your answer. You get an email when a problem lasts for two checks, once a day while it stays, and when it is over. If the checks themselves stop, the alarm in AWS sends the email. `sudo python3 /opt/freeclip/tools/watch.py --print` shows the current state.

## Limits against misuse

- Ten wrong passwords within ten minutes shut an address out for 15 minutes ([fail2ban](fail2ban)). To let one back in: `sudo fail2ban-client set freeclip unbanip <address>`.
- The API, worker and publisher cannot change their own system, only their mounted folders. The worker may use 5 GB of memory, so a bad video cannot take the site down with it.

The owner signs in to `https://freeclip.studio` as `owner`. From PowerShell, copy the site password with the signed-in AWS profile.

```powershell
Set-Clipboard -Value ((aws ssm get-parameter --profile clipr --region ap-south-1 --name /freeclip/owner/site-password --with-decryption --query Parameter.Value --output text).Trim())
```

The site serves the React workspace, including the Clips tool and project history. Caddy authenticates the static site, API requests and media downloads. The API listens on the host's loopback interface. The AWS worker uses Groq for transcription and the configured text provider for selection. Only the worker mounts the Codex session directory. [Gateway configuration](Caddyfile) · [Containers](compose.yml)

## Instagram owner connection

Release the owner gateway first and verify that an authenticated, same-origin `POST /api/v1/publishing/session` sets a secure cookie. The Instagram connection is disabled by default. After the owner approves the real connection, provision these values in the existing root-only `/etc/freeclip/owner-session.env` on the API host.

| Setting | Value |
| --- | --- |
| `CLIPR_META_APP_ID` | Meta app ID for Freeclip Publishing |
| `CLIPR_META_CONFIG_ID` | ID of the Instagram-compatible Facebook Login for Business configuration |
| `CLIPR_META_INSTAGRAM_ACCOUNT_ID` | Graph ID of the intended professional Instagram account |
| `CLIPR_META_APP_SECRET` | Meta app secret, provisioned privately |
| `CLIPR_PUBLISHING_CREDENTIAL_KEY` | Persistent Fernet key dedicated to the publishing credential store |

The callback registered with Meta is `https://freeclip.studio/api/v1/publishing/instagram/callback`. Open the [owner connection page](https://freeclip.studio/api/v1/publishing/instagram/setup) in the authenticated browser and select **Continue to Meta**. The page starts the owner session and opens Meta in the same tab. If the tab stays on Freeclip, use **Open Meta sign-in**. Share only the configured professional account. The callback redirects to `/api/v1/publishing/accounts`, which lists the account ID and username. Verify those against the intended account. The API sets a fresh state for each attempt. Keep the code, tokens and callback query out of verification artifacts. [Meta setup](https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-unified-login/get-started)

This configuration enables account connections while publishing stays disabled. If the token expires or Meta removes access, reconnect. `DELETE /api/v1/publishing/instagram/connection` removes the saved credential and returns `manual_revocation_required`. To revoke the remote grant, remove Freeclip under Meta Business settings → Integrations → Connected apps. To disable the connection routes after disconnecting, remove the five settings and recreate the API after checking for active work. [Meta token management](https://developers.facebook.com/documentation/facebook-login/facebook-login-for-business#supported-access-tokens)

## YouTube Shorts connection

The posting queue can send each clip to Instagram Reels, YouTube Shorts or both. It needs the Instagram settings above plus two more, in both `owner-session.env` for the API and `publisher.env` for the live publisher. Leave them out to keep YouTube off.

| Setting | Value |
| --- | --- |
| `CLIPR_GOOGLE_CLIENT_ID` | Client ID of the Google web client for Freeclip Publishing |
| `CLIPR_GOOGLE_CLIENT_SECRET` | Its secret, kept in `/freeclip/owner/youtube-client-secret` as a SecureString |

Register `https://freeclip.studio/api/v1/publishing/youtube/callback` on the Google client. Under Google Auth Platform → Audience, set the publishing status to **In production**. While it is **Testing**, Google expires the connection after seven days. An app with one user can stay unverified, and Google shows a warning that the owner clicks through. [Token expiry](https://developers.google.com/identity/protocols/oauth2#expiration) · [Verification exceptions](https://support.google.com/cloud/answer/13464323)

Open the [YouTube connection page](https://freeclip.studio/api/v1/publishing/youtube/setup) and choose the channel. Freeclip asks for `youtube.force-ssl` because making a private upload public needs `videos.update`.

Each clip is uploaded as private up to 15 minutes before its slot and made public when the slot is due. Google's documentation says uploads from an unaudited project can be public within the default quota of 100 uploads a day. If YouTube keeps a video private anyway, the post stops at **Needs attention** and later Shorts wait. [Quota and audits](https://developers.google.com/youtube/v3/guides/quota_and_compliance_audits)

## Private Reel staging and dry run

Apply [the publishing storage stack](publishing-s3.yml) in Mumbai with the existing EC2 instance role name. It adds a private bucket and two temporary-credential roles with separate object prefixes. The host role can assume them. Only the matching publisher container mounts each credential directory. Both roles can list the dedicated bucket so S3 returns 404 for a missing object. The bucket denies query-signed access to dry-run objects. [AWS process credentials](https://docs.aws.amazon.com/sdkref/latest/guide/feature-process-credentials.html)

Install `publishing-credentials.py` under `/opt/freeclip` and the service and timer units under `/etc/systemd/system`. Set `FREECLIP_PUBLISHER_ROLE_ARN` in each root-only `/etc/freeclip/publisher-role-<mode>.env` from the storage stack outputs. Enable the appropriate timer and start the matching service once before starting Compose. The service refreshes short-lived credentials in the matching `/run/freeclip` directory. Set `CLIPR_PUBLISHING_S3_BUCKET` and `CLIPR_PUBLISHING_S3_BUCKET_OWNER` in both private publisher env files. Put the five Unified Login settings in `publisher.env` for the live publisher only.

The live service uses the `publishing` profile and starts with sending disabled. Its maintenance loop stages clips while the API and render worker continue independently. `docker compose exec publisher-live python -B publisher_live.py --pause` persists the global pause. Status reconciliation can continue while paused. `--resume` clears the database pause and the sending setting still governs new writes. Keep the server setting off through PUB16. [Compose](compose.yml)

For the AWS dry run, use [the Compose override](compose.publishing-dry-run.yml) with the `publishing-dry-run` profile and its separate project. Create `/var/lib/freeclip/publishing-dry-run` owned by UID and GID 10001 and add the `.clipr-publishing-dry-run` marker there before starting the services. Supply independent API owner-session settings in `publishing-dry-run-api.env` and authorized processing settings in `publishing-dry-run-worker.env`. Configure the dry-run Caddy directory for TLS on loopback port 8443 and proxy to `127.0.0.1:18000`. Use an SSM port forward to reach it. The dry-run publisher uses its own credential mount and S3 prefix. Even when the live sending flag changes, the dry-run service only stages media. Verify both service configurations with `docker compose config --quiet` before starting them. [Compose override rules](https://docs.docker.com/reference/compose-file/merge/)

## Source quality and duration

The owner deployment accepts sources up to three hours long. YouTube downloads prefer the highest available resolution up to 1080p within 6 GiB including audio. Each job reserves up to 13 GiB for separate tracks, the merged file and working space. With the current 20 GiB media budget, a second large job may need to wait until the first releases its reservation. Download and validation each have a three-hour timeout. Saved sources retain their original quality.

## Text generation

The API records a 600-second provider retry window for new jobs. Style selection can use up to ten minutes per request, subject to the job deadline and time reserved for rendering. Existing jobs keep their recorded policy. The optional evidence pass has a separate eight-second limit.

Store the AgentRouter key as an SSM SecureString in `/freeclip/owner/agentrouter` and apply the [host template](host.yml). Verify a synthetic JSON request from the host using the Codex CLI with AgentRouter's Responses API and `deepseek-v4.1-flash`. For the owner's workstation route, run [the AgentRouter tunnel](agentrouter_proxy.py) on loopback and forward that port within the private Tailscale network using Tailscale Serve. The workstation must be online and signed into Windows during clip selection. Keep the authenticated proxy URL in the root-only `/etc/freeclip/agentrouter-proxy.url`. For this route, put `FREECLIP_TEXT_PROVIDER=agentrouter` and `FREECLIP_AGENTROUTER_PROXY_FILE=/etc/freeclip/agentrouter-proxy.url` in `/etc/freeclip/release.env`. The installer defaults to `codex`. The AgentRouter route uses its own key and has no automatic fallback to ChatGPT.

## Download deadlines

The owner deployment sets `CLIPR_CLIP_OUTPUT_RETENTION_MODE=enforce` and `CLIPR_EXPIRE_YOUTUBE_SOURCES=true`. New YouTube Clips jobs get a 20-minute window from completion, including partial results and completed searches with no candidates. A terminal failure also starts the window for a new download. If the job stopped at a used-up limit or a lost sign-in, the download stays for six hours, so that Retry works (`CLIPR_STOPPED_JOB_KEEP_HOURS`). The worker removes downloaded originals, related analysis files and generated media once other uses and active transfers end. The saved link and project records allow a fresh submission. After cleanup, submitting the link requires another download. Direct uploads and pre-policy sources stay in the library.

## When YouTube declines an import

The private deployment uses style selection with timestamped comments and replay peaks when available. Chat is off. Selection uses the configured text provider.

For signed-in Clips jobs, provision a YouTube-only Netscape export on the encrypted host at `/var/lib/freeclip/youtube/session.txt` before running the installer. The directory should belong to root with group 10001 and mode 0750. Use the same ownership and mode 0440 for the file. Only the worker mounts this directory, read-only. The API's standalone import endpoint remains anonymous to YouTube. Never include a session in Git, a build context, a shell command or a log.

To renew a session, atomically replace the file with the same ownership and permissions. The next download reads the new file. To disable it, remove the file and rerun the installer when the queue is idle. Revoke the session with Google if it may have been exposed.

YouTube sometimes asks the Mumbai server for verification before it will supply a video. Open the failed project and choose or drop the matching video under **Continue with your video**. Keep the tab open while the file uploads and Freeclip checks it. Clipping starts automatically with the project's saved settings. If the file was accepted but the job could not start, choose **Find clips from this file** to retry with the uploaded video.

If you already have the video, open a new Clips project, set any preferences you want, then choose or drop the file under **Source video**. Freeclip transcribes it, selects moments and renders the clips on AWS. You can leave the page once the job starts and return to the project for your downloads. To pick the interval yourself, select **Choose a cut manually** before choosing the file. For your own YouTube upload, you can get a copy from YouTube Studio. [YouTube's download instructions](https://support.google.com/youtube/answer/56100)

When you paste the same link again, the private owner site first asks YouTube for the video. If YouTube again requests human verification, Freeclip can use a source previously accepted for that exact video in the owner's workspace. It checks the stored file and SHA-256 before reuse. This cross-project lookup is enabled in the authenticated single-owner deployment with `CLIPR_REUSE_SAVED_YOUTUBE_SOURCES`. Shared deployments default to off.

For a first-time link challenged by YouTube, the owner site also checks Wikimedia Commons. The file's original upload record and current source credit must identify the same YouTube video and channel. Freeclip accepts one matching public-domain or CC0 video with a single file revision. It checks the downloaded bytes against Commons' published size and SHA-1, decodes the file and requires an audio track before starting transcription. The registered source preserves the YouTube link and credits the Commons file page. Visitors use the usual Clips form. When neither source can supply the original with audio, the project offers the source-file upload described above. The owner deployment enables this lookup with `CLIPR_YOUTUBE_COMMONS_FALLBACK=true`.

The owner worker allows up to 4½ hours for a saved-video retry, the same ceiling as a fresh link. HD rendering on its standard-credit EC2 instance can take longer than the source video's running time after its burst credits run out. `CLIPR_SAVED_YOUTUBE_JOB_MIN_SECONDS` applies to new jobs with a verified import for the same URL. Its default is zero, and `CLIPR_YOUTUBE_JOB_TIMEOUT_SECONDS` caps the resulting deadline.

If a render stops after publishing some clips, **Retry from saved video** can carry those MP4s into the new revision. It verifies each file and its saved playback settings. It renders missing clips, and renders fresh outputs when you change options such as captions or gameplay.

For command-line recovery, open the failed job and copy its project URL, including `?job=`. From the workspace root, pass that link and the path to a video you have permission to process.

```powershell
backend/.venv/Scripts/python.exe backend/deploy/owner/recover.py "<failed Freeclip project URL>" "D:\Videos\original.mp4"
```

The tool uses the site's authenticated upload and submission endpoints, verifies the file's SHA-256 and prints the results link. Repeating the command for the same failed job and file returns the accepted recovery. [Recovery command](recover.py)

## Server operations

The CloudFormation stack is `freeclip-owner` in Mumbai. Supply the VPC, subnet, Ubuntu 24.04 amd64 image and reserved Elastic IP allocation to the host template. Name.com's root A record points to that address. **Before you update this stack,** look for "Replacement" in the change set. A changed launch template makes CloudFormation start a new server with an empty disk. The host accepts HTTP for redirection and certificate validation, and HTTPS for the workspace. Use Systems Manager Session Manager for administration. [Host template](host.yml)

Store the Groq key in `/freeclip/owner/groq` and a high-entropy site password in `/freeclip/owner/site-password` as SSM SecureString parameters in `ap-south-1`. Then run the installer as described under [Release workflow](#release-workflow). It hashes the site password and lets Caddy obtain HTTPS.

To renew the worker's personal sign-in, enable device-code sign-in in ChatGPT Settings → Security. In a Systems Manager session, run the following and complete the device flow in the owner's browser.

```sh
sudo docker exec -it freeclip-worker-1 sh -c 'exec "$CLIPR_CODEX_BINARY" --no-daemon login --device-auth'
sudo docker exec freeclip-worker-1 sh -c '"$CLIPR_CODEX_BINARY" --no-daemon login status'
```

The encrypted root disk holds projects and media under `/var/lib/freeclip/media`, the worker session under `/var/lib/freeclip/worker-codex` and Caddy's certificate state under `/var/lib/freeclip/caddy-data`. The volume survives instance termination. Before replacing the instance, stop the services and snapshot the volume so you can restore the workspace and its credentials privately. Storage and the allocated public IPv4 address are metered independently of compute.

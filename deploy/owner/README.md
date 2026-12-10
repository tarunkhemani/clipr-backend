# Freeclip personal workspace

The owner signs in to `https://freeclip.studio` as `owner`. From PowerShell, copy the site password with the signed-in AWS profile.

```powershell
Set-Clipboard -Value ((aws ssm get-parameter --profile clipr --region ap-south-1 --name /freeclip/owner/site-password --with-decryption --query Parameter.Value --output text).Trim())
```

The site serves the React workspace, including the Clips tool and project history. Caddy authenticates the static site, API requests and media downloads. The API listens on the host's loopback interface. The AWS worker uses Groq for transcription and the owner's ChatGPT sign-in through Codex for selection. Only the worker mounts the Codex session directory. [Gateway configuration](Caddyfile) · [Containers](compose.yml)

## When YouTube declines an import

YouTube sometimes asks the Mumbai server for human verification before it will supply a public video. In the failed project, choose the corresponding original under **Source video**. After the upload finishes, select **Find clips from this file**. Freeclip checks the video and starts a new revision with the project's audience, clip lengths, gameplay and caption choices.

When you paste the same link again, the private owner site first asks YouTube for the video. If YouTube again requests human verification, Freeclip can use a source previously accepted for that exact video in the owner's workspace. It checks the stored file and SHA-256 before reuse. This cross-project lookup is enabled in the authenticated single-owner deployment with `CLIPR_REUSE_SAVED_YOUTUBE_SOURCES`. Shared deployments default to off.

The owner worker allows up to 4½ hours for a saved-video retry, the same ceiling as a fresh link. HD rendering on its standard-credit EC2 instance can take longer than the source video's running time after its burst credits run out. `CLIPR_SAVED_YOUTUBE_JOB_MIN_SECONDS` applies to new jobs with a verified import for the same URL. Its default is zero, and `CLIPR_YOUTUBE_JOB_TIMEOUT_SECONDS` caps the resulting deadline.

If a render stops after publishing some clips, **Retry from saved video** can carry those MP4s into the new revision. It verifies each file and its saved playback settings. It renders missing clips, and renders fresh outputs when you change options such as captions or gameplay.

For command-line recovery, open the failed job and copy its project URL, including `?job=`. From the workspace root, pass that link and the path to a video you have permission to process.

```powershell
backend/.venv/Scripts/python.exe backend/deploy/owner/recover.py "<failed Freeclip project URL>" "D:\Videos\original.mp4"
```

The tool uses the site's authenticated upload and submission endpoints, verifies the file's SHA-256 and prints the results link. Repeating the command for the same failed job and file returns the accepted recovery. [Recovery command](recover.py)

## Server operations

The CloudFormation stack is `freeclip-owner` in Mumbai. Supply the VPC, subnet, Ubuntu 24.04 amd64 image and reserved Elastic IP allocation to the host template. Name.com's root A record points to that address. The host accepts HTTP for redirection and certificate validation, and HTTPS for the workspace. Use Systems Manager Session Manager for administration. [Host template](host.yml)

Store the Groq key in `/freeclip/owner/groq` and a high-entropy site password in `/freeclip/owner/site-password` as SSM SecureString parameters in `ap-south-1`. Place this deployment directory on the instance, then run `sudo bash install.sh <backend-commit> <frontend-commit>` from it with full Git commit IDs. The installer builds the pinned application sources, hashes the site password, starts the services and lets Caddy obtain HTTPS. It can be rerun with the same revisions. [Installer](install.sh)

To renew the worker's personal sign-in, enable device-code sign-in in ChatGPT Settings → Security. In a Systems Manager session, run the following and complete the device flow in the owner's browser.

```sh
sudo docker exec -it freeclip-worker-1 sh -c 'exec "$CLIPR_CODEX_BINARY" --no-daemon login --device-auth'
sudo docker exec freeclip-worker-1 sh -c '"$CLIPR_CODEX_BINARY" --no-daemon login status'
```

The encrypted root disk holds projects and media under `/var/lib/freeclip/media`, the worker session under `/var/lib/freeclip/worker-codex` and Caddy's certificate state under `/var/lib/freeclip/caddy-data`. The volume survives instance termination. Before replacing the instance, stop the services and snapshot the volume so you can restore the workspace and its credentials privately. Storage and the allocated public IPv4 address are metered independently of compute.

# Freeclip personal workspace

The owner signs in to `https://freeclip.studio` as `owner`. From PowerShell, copy the site password with the signed-in AWS profile.

```powershell
Set-Clipboard -Value ((aws ssm get-parameter --profile clipr --region ap-south-1 --name /freeclip/owner/site-password --with-decryption --query Parameter.Value --output text).Trim())
```

The site serves the React workspace, including the Clips tool and project history. Caddy authenticates the static site, API requests and media downloads. The API listens on the host's loopback interface. The AWS worker uses Groq for transcription and the owner's ChatGPT sign-in through Codex for selection. Only the worker mounts the Codex session directory. [Gateway configuration](Caddyfile) · [Containers](compose.yml)

## When YouTube declines an import

During the launch check, YouTube requested human verification when the Mumbai host tried to download a NASA video. The worker completed the project using the publisher's original video file.

If you have the corresponding original video and permission to process it, open the failed job and copy its project URL, including `?job=`. From the workspace root, run the following with your actual project link and file path.

```powershell
backend/.venv/Scripts/python.exe backend/deploy/owner/recover.py "<failed Freeclip project URL>" "D:\Videos\original.mp4"
```

The tool uploads the file over authenticated HTTPS and checks its SHA-256. Through AWS Systems Manager it queues a new revision in the same project using the existing saved-source workflow and the project's current clip preferences. It prints the results link. Repeating the command for the same job and file returns the same recovery. The site's **Review video** button continues to open manual review. [Recovery command](recover.py) · [Saved-source submission](resume_source.py)

## Server operations

The CloudFormation stack is `freeclip-owner` in Mumbai. Supply the VPC, subnet, Ubuntu 24.04 amd64 image and reserved Elastic IP allocation to the host template. Name.com's root A record points to that address. The host accepts HTTP for redirection and certificate validation, and HTTPS for the workspace. Use Systems Manager Session Manager for administration. [Host template](host.yml)

Store the Groq key in `/freeclip/owner/groq` and a high-entropy site password in `/freeclip/owner/site-password` as SSM SecureString parameters in `ap-south-1`. Place this deployment directory on the instance, then run `sudo bash install.sh <backend-commit> <frontend-commit>` from it with full Git commit IDs. The installer builds the pinned application sources, hashes the site password, starts the services and lets Caddy obtain HTTPS. It can be rerun with the same revisions. [Installer](install.sh)

To renew the worker's personal sign-in, enable device-code sign-in in ChatGPT Settings → Security. In a Systems Manager session, run the following and complete the device flow in the owner's browser.

```sh
sudo docker exec -it freeclip-worker-1 sh -c 'exec "$CLIPR_CODEX_BINARY" --no-daemon login --device-auth'
sudo docker exec freeclip-worker-1 sh -c '"$CLIPR_CODEX_BINARY" --no-daemon login status'
```

The encrypted root disk holds projects and media under `/var/lib/freeclip/media`, the worker session under `/var/lib/freeclip/worker-codex` and Caddy's certificate state under `/var/lib/freeclip/caddy-data`. The volume survives instance termination. Before replacing the instance, stop the services and snapshot the volume so you can restore the workspace and its credentials privately. Storage and the allocated public IPv4 address are metered independently of compute.

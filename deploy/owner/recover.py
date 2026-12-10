"""Resume a failed hosted YouTube import using the owner's corresponding source file."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import parse_qs, urlsplit

import requests

ORIGIN = "https://freeclip.studio"
AWS = ["aws", "--profile", "clipr", "--region", "ap-south-1", "--no-cli-pager", "--output", "json"]


def aws(*args):
    reply = subprocess.run([*AWS, *args], capture_output=True, text=True)
    if reply.returncode:
        raise RuntimeError(reply.stderr.strip())
    return json.loads(reply.stdout)


def job_id(value):
    if value.startswith(ORIGIN + "/projects/"):
        value = parse_qs(urlsplit(value).query).get("job", [""])[0]
    if not re.fullmatch("[a-f0-9]{32}", value):
        raise argparse.ArgumentTypeError("Use the failed job ID or its Freeclip project URL.")
    return value


def submit_saved_source(failed, asset, checksum, revision):
    if not re.fullmatch("[a-f0-9]{32}", asset) or not re.fullmatch("[a-f0-9]{64}", checksum):
        raise ValueError("Invalid source asset or checksum")
    stacks = aws("cloudformation", "describe-stacks", "--stack-name", "freeclip-owner")["Stacks"]
    instance = next(o["OutputValue"] for o in stacks[0]["Outputs"] if o["OutputKey"] == "InstanceId")
    script = Path(__file__).with_name("resume_source.py").read_text(encoding="utf-8")
    command = (f"docker exec -i freeclip-api-1 python -B - {failed} {asset} {checksum} {int(revision)} "
               f"<<'FREECLIP_PY'\n{script}\nFREECLIP_PY")
    request = {"DocumentName": "AWS-RunShellScript", "InstanceIds": [instance],
               "Comment": "Recover a Freeclip owner source", "Parameters": {"commands": [command]}}
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "request.json"
        path.write_text(json.dumps(request), encoding="utf-8")
        sent = aws("ssm", "send-command", "--cli-input-json", "file://" + str(path))
    target = ["--command-id", sent["Command"]["CommandId"], "--instance-id", instance]
    subprocess.run([*AWS, "ssm", "wait", "command-executed", *target], capture_output=True)
    reply = aws("ssm", "get-command-invocation", *target)
    if reply["Status"] != "Success":
        raise RuntimeError(reply["StandardErrorContent"].strip() or reply["Status"])
    return json.loads(reply["StandardOutputContent"].strip().splitlines()[-1])


def recover(failed, source):
    password = aws("ssm", "get-parameter", "--name", "/freeclip/owner/site-password",
                   "--with-decryption", "--query", "Parameter.Value")
    with source.open("rb") as video, requests.Session() as site:
        site.trust_env = False
        site.auth = ("owner", password)

        def get(path, **kwargs):
            return site.get(ORIGIN + path, timeout=30, allow_redirects=False, **kwargs)

        status = get("/api/status/" + failed)
        status.raise_for_status()
        original = status.json()
        if original["status"] != "error" or original["stage"] != "import":
            raise ValueError("Choose the project link for a failed YouTube import.")
        project = original["project_id"]
        checksum = hashlib.file_digest(video, "sha256").hexdigest()
        previous = get("/api/v1/submissions", headers={"X-Clipr-Client-ID": "owner-file-recovery"},
                       params={"project_id": project, "key": failed + ":" + checksum})
        if previous.status_code == 200:
            return previous.json()
        if previous.status_code != 404:
            previous.raise_for_status()
        draft = get(f"/api/v1/projects/{project}/draft")
        draft.raise_for_status()
        revision = draft.json()["project"]["current_revision"]
        video.seek(0)
        upload = site.post(ORIGIN + "/api/v1/assets/upload", data=video,
                           headers={"Content-Type": "application/octet-stream", "Origin": ORIGIN},
                           timeout=(15, 1200), allow_redirects=False)
        upload.raise_for_status()
        asset = upload.json()
        if asset["sha256"] != checksum:
            raise ValueError("The hosted upload checksum differs from the local file.")
        return submit_saved_source(failed, asset["id"], checksum, revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("failed_job", type=job_id, help="Freeclip project URL with ?job= or the job ID")
    parser.add_argument("source", type=Path, help="Original video file you have permission to process")
    args = parser.parse_args()
    try:
        job = recover(args.failed_job, args.source)
    except (OSError, RuntimeError, ValueError, requests.RequestException) as error:
        parser.exit(1, f"Source recovery failed: {error}\n")
    print(f"{ORIGIN}/projects/{job['project_id']}?job={job['id']}")

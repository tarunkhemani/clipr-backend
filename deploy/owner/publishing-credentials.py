"""Refresh the scoped publisher's temporary credentials on the EC2 host."""
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import boto3


def write_private(directory, name, text):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as staged:
        path = Path(staged.name)
        try:
            staged.write(text)
            staged.flush()
            os.fchown(staged.fileno(), 0, 10001)
            os.fchmod(staged.fileno(), 0o440)
            path.replace(directory / name)
        finally:
            path.unlink(missing_ok=True)


def main(mode):
    role = os.environ["FREECLIP_PUBLISHER_ROLE_ARN"]
    if mode not in {"live", "dry-run"} or not re.fullmatch(r"arn:aws:iam::[0-9]{12}:role/[A-Za-z0-9_+=,.@-]+", role):
        raise ValueError("Invalid publishing role or mode")
    credentials = boto3.client("sts", region_name="ap-south-1").assume_role(
        RoleArn=role, RoleSessionName=f"freeclip-publisher-{mode}", DurationSeconds=3600)["Credentials"]
    directory = Path("/run/freeclip") / f"publisher-{mode}"
    directory.mkdir(parents=True, mode=0o750, exist_ok=True)
    os.chown(directory, 0, 10001)
    directory.chmod(0o750)
    credentials["Version"] = 1
    credentials["Expiration"] = credentials["Expiration"].isoformat()
    write_private(directory, "credentials.json", json.dumps(credentials))
    write_private(directory, "config", "[default]\ncredential_process = /bin/cat /run/freeclip-aws/credentials.json\n")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as failure:
        print(f"Publishing credential refresh failed ({type(failure).__name__})", file=sys.stderr)
        raise SystemExit(1) from None

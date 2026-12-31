"""Back up what cannot be made again: the database and the private settings. Encrypted before it leaves the server.

    python3 backup.py make                         on the server, every night (freeclip-backup.timer)
    python3 backup.py restore FILE KEY FOLDER      anywhere, into a new or empty folder

The server holds only the certificate, so whoever breaks into it cannot read earlier backups.
The key belongs to the owner and stays off the server. Without it a backup cannot be opened.
Needs only Python and OpenSSL 3, and boto3 for the upload.
"""
from contextlib import closing
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

DATABASE = Path("/var/lib/freeclip/media/clipr.sqlite3")
SETTINGS = Path("/etc/freeclip")
STATE = Path("/var/lib/freeclip/last-backup.json")
# The ChatGPT and YouTube sign-ins are left out. They can be renewed in minutes, and a copy would be one more risk.


def openssl(*arguments):
    subprocess.run(["openssl", *map(str, arguments)], check=True, capture_output=True)


def copy_database(source, target):
    with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True)) as live, closing(sqlite3.connect(target)) as copy:
        live.backup(copy)
        if copy.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("The copy of the database is damaged")


def make(folder, *, database=DATABASE, settings=SETTINGS, now=None):
    """Write one encrypted backup into the folder and return its path."""
    now = now or datetime.now(timezone.utc)
    target = Path(folder) / f"freeclip-{now:%Y%m%dT%H%M%SZ}.tar.gz.cms"
    with TemporaryDirectory(dir=folder) as work:
        copy, plain = Path(work) / "clipr.sqlite3", Path(work) / "backup.tar.gz"
        copy_database(Path(database), copy)
        with tarfile.open(plain, "w:gz") as archive:
            archive.add(copy, "clipr.sqlite3")
            for path in sorted(Path(settings).glob("*.env")):
                archive.add(path, f"settings/{path.name}")
            note = json.dumps({"made_at": now.isoformat(), "revisions": os.environ.get("FREECLIP_REVISIONS", "")}).encode()
            entry = tarfile.TarInfo("backup.json")
            entry.size = len(note)
            archive.addfile(entry, io.BytesIO(note))
        staged = Path(work) / "encrypted"
        openssl("cms", "-encrypt", "-binary", "-aes-256-gcm", "-outform", "DER", "-in", plain, "-out", staged,
                Path(settings) / "backup-certificate.pem")
        staged.replace(target)
    return target


def restore(backup, key, folder):
    """Decrypt and check a backup. A changed or cut-off file is refused."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Choose an empty folder, so that nothing is overwritten")
    with TemporaryDirectory() as work:
        plain = Path(work) / "backup.tar.gz"
        openssl("cms", "-decrypt", "-binary", "-inform", "DER", "-in", backup, "-inkey", key, "-out", plain)
        with tarfile.open(plain) as archive:
            archive.extractall(folder, filter="data")
    with closing(sqlite3.connect(folder / "clipr.sqlite3")) as database:
        if database.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("The database in this backup is damaged")
        counts = {table: database.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                  for table in ("projects", "jobs", "assets", "publishing_deliveries")}
    return {**json.loads((folder / "backup.json").read_text()), "settings": len(list((folder / "settings").glob("*"))), **counts}


def upload(path, bucket):
    import boto3
    name = f"nightly/{path.name}"
    client = boto3.client("s3", region_name="ap-south-1")
    client.upload_file(str(path), bucket, name, ExtraArgs={"ServerSideEncryption": "AES256"})


def main(arguments):
    if arguments[:1] == ["restore"] and len(arguments) == 4:
        print(json.dumps(restore(*arguments[1:]), indent=2))
        return
    if arguments != ["make"]:
        raise SystemExit(__doc__)
    os.umask(0o077)
    bucket = os.environ["FREECLIP_BACKUP_BUCKET"]
    with TemporaryDirectory(dir=STATE.parent) as folder:
        path = make(folder)
        size = path.stat().st_size
        upload(path, bucket)
    staged = STATE.with_suffix(".new")
    staged.write_text(json.dumps({"made_us": int(datetime.now(timezone.utc).timestamp() * 1_000_000), "name": path.name, "bytes": size}))
    staged.replace(STATE)
    print(f"Backed up {path.name}, {size} bytes")


if __name__ == "__main__":
    main(sys.argv[1:])

"""Read a bounded local evidence file under the worker's process deadline."""
import stat
import sys

from app.domain.clip_evidence import ADAPTER_VERSIONS, MAX_FIXTURE_BYTES, YOUTUBE_REPLAY_SAMPLE_VERSION
from app.domain.strict_json import strict_json
from app.media.assets import AssetStore, safe_id
from app.media.errors import MediaError


def main(root, adapter, asset_id, mode=None, *part):
    """`part`: where a source that is only a part begins in its video, and how long that video is, in microseconds."""
    part = tuple(int(value) for value in part)
    if adapter not in ADAPTER_VERSIONS:
        return 3
    try:
        store = AssetStore(root)
        suffix, limit = ".json", MAX_FIXTURE_BYTES
        if adapter == "youtube_chat":
            from app.media.chat_evidence import MAX_ARCHIVE_BYTES, read_chat_evidence

            suffix, limit = ".jsonl", MAX_ARCHIVE_BYTES
        path = store.check(store.root / "clip-evidence" / adapter / f"{safe_id(asset_id)}{suffix}")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return 3
        with path.open("rb") as fixture:
            if adapter == "youtube_chat":
                raw = read_chat_evidence(fixture).model_dump_json()
            else:
                data = fixture.read(MAX_FIXTURE_BYTES + 1)
                if len(data) > MAX_FIXTURE_BYTES:
                    return 3
                raw = data.decode("utf-8")
        if adapter == "youtube_comments":
            from app.media.comment_evidence import CommentFixture

            fixture = CommentFixture.model_validate(strict_json(raw))
            raw = fixture.evidence(prefer_humor=mode == "funny", start_us=part[0] if part else 0).model_dump_json()
        elif adapter == "youtube_replay" and mode == "supplied":
            from app.domain.replay import SuppliedReplayGraph

            record = strict_json(raw)
            if isinstance(record, dict) and record.get("adapter_version") == YOUTUBE_REPLAY_SAMPLE_VERSION:
                raw = SuppliedReplayGraph.model_validate(record).evidence(part=part or None).model_dump_json()
        sys.stdout.buffer.write(raw.encode("utf-8"))
    except FileNotFoundError:
        return 2
    except (MediaError, ValueError, TypeError, RecursionError, OverflowError):
        return 3
    except OSError:
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))

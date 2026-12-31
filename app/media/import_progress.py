"""Which piece of a download is being fetched, for the page only.

The saved job keeps its fraction as before. The piece count lives in one small file that each
download overwrites, so older versions of Clipr can still read every job. Losing it is harmless.
"""
import json
import os
from pathlib import Path

NAME = "import-progress.json"
# The import step counts the download first and then the check of the file.
IMPORT_CHECK_FROM, IMPORT_CHECK_SHARE = 0.7, 0.29


def write_pieces(root, attempt_id, value):
    path = Path(root) / NAME
    draft = path.with_suffix(".tmp")
    try:
        draft.write_text(json.dumps({**value, "attempt_id": attempt_id}), encoding="ascii")
        os.replace(draft, path)  # Windows refuses this while the page reads the file. The next piece tries again.
    except OSError:
        pass


def read_pieces(root, attempt_id):
    """The track, piece and number of pieces, or None when this attempt has not reported any."""
    try:
        value = json.loads((Path(root) / NAME).read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict) or value.get("attempt_id") != attempt_id:
        return None
    piece, pieces = value.get("piece"), value.get("pieces")
    if type(piece) is not int or type(pieces) is not int or not 0 <= piece <= pieces or not pieces:
        return None
    return value.get("track"), piece, pieces

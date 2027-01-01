"""Captions that Clipr writes itself: the title of the finished clip, as "Post" on that clip fills it in."""
import re
import unicodedata
from typing import Literal

from app.domain.base import Contract
from app.domain.publishing_metadata import ApprovedReelCaption

# Far below what Instagram (2,200 characters) and YouTube (5,000 bytes) take, and a title is never this long.
LONGEST = 1000
UNNAMED = "Untitled clip"  # What a clip is called that nobody named.


class WrittenCaption(Contract):
    """The owner lets Clipr write this caption once the clip exists."""
    written_by: Literal["clipr"]
    visibility: Literal["public"]


def written_caption(*candidates):
    """The first usable text, made to fit the caption rules. Without one the clip goes out without a caption."""
    for candidate in candidates:
        text = "".join(" " if c in "<>" or unicodedata.category(c) in {"Cc", "Cs"} else c for c in str(candidate or ""))
        text = " ".join(text.split())
        if not text or text == UNNAMED:
            continue
        if len(tags := list(re.finditer(r"(?<!\w)#\w+", text))) > 5:
            text = text[:tags[4].end()] + text[tags[4].end():].replace("#", "")
        return ApprovedReelCaption(reel_caption=text[:LONGEST].strip(), without_caption=False, visibility="public")
    return ApprovedReelCaption(reel_caption="", without_caption=True, visibility="public")

"""Captions that Clipr writes itself: the title of the finished clip, as "Post" on that clip fills it in."""
import re
import string
import unicodedata
from typing import Annotated, Literal

from pydantic import AfterValidator, Field

from app.domain.base import Contract
from app.domain.hashtags import MOST, checked_hashtags
from app.domain.publishing_metadata import ApprovedReelCaption

# Far below what Instagram (2,200 characters) and YouTube (5,000 bytes) take, and a title is never this long.
LONGEST = 1000
UNNAMED = "Untitled clip"  # What a clip is called that nobody named.


class WrittenCaption(Contract):
    """The owner lets Clipr write this caption once the clip exists."""
    written_by: Literal["clipr"]
    visibility: Literal["public"]
    # Left out when empty, so that an older version can read every other link.
    hashtags: Annotated[str, AfterValidator(checked_hashtags)] = Field(default="", exclude_if=lambda value: not value)


def written_caption(*candidates, hashtags=""):
    """The first usable text, made to fit the caption rules, with the owner's hashtags below it.

    The owner's hashtags come first: one in the text that repeats them, or is one too many, stays as a plain word.
    Without a text they go out alone, and without both the clip goes out without a caption.
    """
    own = hashtags.split()
    repeated = {tag.casefold() for tag in own}
    for candidate in candidates:
        text = "".join(" " if c in "<>" or unicodedata.category(c) in {"Cc", "Cs"} else c for c in str(candidate or ""))
        text = " ".join(text.split())
        if not text or text == UNNAMED:
            continue
        if own:
            text = re.sub(r"(?<!\w)#(\S+)", lambda tag: tag[1] if tag[0].rstrip(string.punctuation).casefold() in repeated else tag[0], text)
        room = MOST - len(own)
        if len(tags := list(re.finditer(r"(?<!\w)#\w+", text))) > room:
            kept = tags[room - 1].end() if room else 0
            text = text[:kept] + text[kept:].replace("#", "")
        text = "\n\n".join(filter(None, (text[:LONGEST - len(hashtags)].strip(), hashtags)))
        return ApprovedReelCaption(reel_caption=text, without_caption=False, visibility="public")
    return ApprovedReelCaption(reel_caption=hashtags, without_caption=not hashtags, visibility="public")

"""The owner's own hashtags, which go below a clip's caption. `deploy/owner/install.sh` looks for this file before going back."""
import re
import unicodedata

MOST = 5  # Instagram's limit for one post.
LONGEST = 100


def checked_hashtags(value):
    """Hashtags as the page sends them: "#gaming #valorant". Hindi vowel signs are marks (M), and its words can hold joiners."""
    tags = value.split(" ") if value else []
    for tag in tags:
        name = tag[1:]
        if (not tag.startswith("#") or not re.match(r"\w", name) or len(name) > LONGEST
                or any(c not in "_\u200c\u200d" and unicodedata.category(c)[0] not in "LNM" for c in name)):
            raise ValueError("Use hashtags of letters, numbers and underscores")
    if len(tags) > MOST:
        raise ValueError("Use up to five hashtags")
    return value


def without_hashtags(text):
    """A caption without the hashtags below it, for places where they do not belong, such as a title."""
    return re.sub(r"(?:^|\n\n)#\S+(?: #\S+)*$", "", text)

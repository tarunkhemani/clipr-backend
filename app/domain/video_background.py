"""What is known about a recording before anybody listens to it, and the spelling hints taken from it.

The title, channel and description come from YouTube, and the note from the owner's "What is this video?" box.
All of it is data written by other people, so nothing in it may be followed as an instruction.
"""
import re
import unicodedata

BACKGROUND_VERSION = "video-background-v1"
MAX_TITLE = 200
MAX_CHANNEL = 100
MAX_DESCRIPTION = 1500
MAX_WEB_NOTES = 8
MAX_WEB_NOTE = 240
# Whisper reads at most 224 tokens of prompt. In some scripts every few bytes are a token.
MAX_HINT_BYTES = 600

LINK = re.compile(r"https?://|www\.|\S+@\S+\.\w|\b\w[\w-]*\.(?:com|co|me|gg|tv|ly|org|net|in|io)/", re.IGNORECASE)
CAPITALIZED = r"(?:[A-Z][\w'’]*[^\W_]|[a-z]{1,2}[A-Z]\w+|[A-Z])"
NAME = re.compile(rf"\b{CAPITALIZED}(?:[ -]{CAPITALIZED})*\b")
CHAPTER = re.compile(r"\W*\d{1,2}:\d\d")
SHOUTED = re.compile(r"\b[A-Z]{5,}\b")
# Words that are often capitalized without naming anything.
COMMON = frozenset("""a an and are as at be but by check click do download follow for from get how i i'm if in is it join
    keep like my new no not of on or order our out see so subscribe support thank thanks that the their there these they
    this to today use visit watch we what when where who why will with you your""".split())


def _tidy(text):
    """Drop symbols, emoji and control characters that carry no name, and collapse spaces."""
    kept = (" " if unicodedata.category(char)[0] in "CZ" and char not in "\u200c\u200d" or unicodedata.category(char) == "So"
            else char for char in unicodedata.normalize("NFC", text))
    return " ".join("".join(kept).split())


def _cut(text, limit):
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip()


def clean_description(text):
    """Keep the lines that describe the video. Lines with links are almost always adverts and social accounts."""
    lines = []
    for line in text.splitlines():
        line = _tidy(line)
        if not any(char.isalnum() for char in line) or LINK.search(line) or all(word.startswith("#") for word in line.split()):
            continue
        if line.endswith(":") and len(line.split()) < 6:
            continue  # A heading for links that were left out.
        if line not in lines:
            lines.append(line)
    return _cut("\n".join(lines), MAX_DESCRIPTION)


def video_background(title=None, channel=None, description=None):
    """The part of YouTube's record worth keeping with an import, or None when there is nothing to keep."""
    fields = {"title": (title, lambda text: _cut(_tidy(text), MAX_TITLE)),
              "channel": (channel, lambda text: _cut(_tidy(text), MAX_CHANNEL)),
              "description": (description, clean_description)}
    kept = {name: clean(value) for name, (value, clean) in fields.items() if isinstance(value, str)}
    return {name: value for name, value in kept.items() if value} or None


def web_notes(notes):
    """Tidy what a web search returned. Anything with a link is left out."""
    if not isinstance(notes, list) or not all(isinstance(note, str) for note in notes):
        raise ValueError("Web notes must be a list of sentences.")
    kept = [_cut(_tidy(note), MAX_WEB_NOTE) for note in notes if not LINK.search(note)]
    return [note for note in dict.fromkeys(kept) if note][:MAX_WEB_NOTES]


def with_note(background, note, web=None):
    """Join what YouTube says with what the owner wrote and what a search found."""
    note = (note or "").strip()
    return {**(background or {}), **({"note": note} if note else {}), **({"web": web} if web else {})} or None


def _quiet(text):
    """Whisper copies the style of its prompt, so an all-capitals title would shout in the captions."""
    letters = [char for char in text if char.isalpha()]
    if len(letters) > 8 and sum(char.isupper() for char in letters) > .7 * len(letters):
        return " ".join(word.capitalize() for word in text.split())
    return SHOUTED.sub(lambda match: match.group().capitalize(), text)


def names_in(text):
    """Capitalized names in the order they appear. A lone capital that only starts a sentence is not a name."""
    names, seen = [], set()
    for line in text.splitlines():
        if CHAPTER.match(line):
            continue  # Chapter titles capitalize every word.
        for match in NAME.finditer(line):
            words = match.group().split(" ")
            while words and words[0].casefold() in COMMON:
                words.pop(0)
            while words and words[-1].casefold() in COMMON:
                words.pop()
            before = line[:match.start()].rstrip()
            starts_sentence = not before or before[-1] in ".!?:•-–—|"
            if not words or len(words) == 1 and (len(words[0]) < 3 or starts_sentence and words[0][1:].islower()):
                continue
            name = " ".join(words)
            if name.casefold() not in seen:
                seen.add(name.casefold())
                names.append(name)
    return names


def spelling_hint(background):
    """One short prompt for Whisper: what the video is, then names it is likely to hear."""
    if not background:
        return None
    parts = []
    for field in ("title", "channel", "note"):
        text = _quiet(_tidy(background.get(field) or ""))
        if text:
            parts.append(text if text[-1] in ".!?…।" else text + ".")
    hint = ""
    for part in parts:
        candidate = f"{hint} {part}".strip()
        while len(candidate.encode("utf-8")) > MAX_HINT_BYTES:
            candidate = candidate.rsplit(" ", 1)[0] if " " in candidate else ""
        hint = candidate
    listed = []
    known = hint.casefold()
    for name in names_in(_quiet(background.get("description") or "")):
        if name.casefold() in known:
            continue
        if len(f"{hint} {', '.join([*listed, name])}.".encode("utf-8")) > MAX_HINT_BYTES:
            break
        listed.append(name)
    return f"{hint} {', '.join(listed)}.".strip() if listed else hint or None

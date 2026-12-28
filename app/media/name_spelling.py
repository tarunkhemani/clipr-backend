"""Correct the spelling of known names, using a second reading that was told about them.

A hint makes Whisper spell names well, but it also makes it skip speech and hear names that were not said.
So the reading without a hint stays the transcript. The hinted one can only respell a word when it heard a known
name at that same place, the two sound alike, and the word was already written like a name.
"""
from difflib import SequenceMatcher
import re

from app.domain.speech import text_key
from app.domain.timeline import Interval
from app.domain.video_background import COMMON
from app.providers.word_timing import SHORTEST_WORD_US

SPELLING_VERSION = "name-spelling-v1"
MIN_ALIKE = 0.8
MIN_SOUNDS = 4  # Shorter skeletons fit too many ordinary words.
MAX_NAME_WORDS = 3
NEARBY_US = 1_500_000
SOUNDS = (("ph", "f"), ("ck", "k"), ("sch", "s"), ("sh", "s"), ("x", "ks"), ("q", "k"), ("z", "s"), ("w", ""), ("h", ""), ("y", ""))


def sound(text):
    """A rough consonant skeleton, so that Kassanat, Casanet and Kai Cenat look the same."""
    text = re.sub(r"c(?=[eiy])", "s", text_key(text))
    for spelling, plain in (*SOUNDS, ("c", "k")):
        text = text.replace(spelling, plain)
    vowels = re.sub(r"(?<=.)[aeiou]", "", text)
    return re.sub(r"(.)\1+", r"\1", vowels)


def known_names(hint):
    """Names in the hint, as runs of one to three capitalized words, by how they are written and how they sound."""
    written, heard = {}, {}
    for part in re.split(r"[^\w'’\s]+", hint or ""):
        run = []
        for word in [*part.split(), None]:
            if word and len(text_key(word)) >= 2 and text_key(word) not in COMMON and any(char.isupper() for char in word):
                run.append(word)
                continue
            for start in range(len(run)):
                for stop in range(start + 1, min(len(run), start + MAX_NAME_WORDS) + 1):
                    name = run[start:stop]
                    if len(text_key("".join(name))) >= 3:
                        written.setdefault(text_key("".join(name)), name)
                        if len(sound("".join(name))) >= MIN_SOUNDS:
                            heard.setdefault(sound("".join(name)), name)
            run = []
    return written, heard


def _names(words, written, heard):
    """Where the hinted reading heard a known name: (first, last, spelling), longest first."""
    output = []
    for length in range(MAX_NAME_WORDS, 0, -1):
        for start in range(len(words) - length + 1):
            part = words[start:start + length]
            joined = "".join(re.sub(r"['’]s\W*$", "", word.text) for word in part)
            name = written.get(text_key(joined)) or heard.get(sound(joined))
            # Titles capitalize every word, so an ordinary word only counts when it was heard as a name.
            if name and part[0].text[:1].isupper() and not any(start < right and left < start + length for left, right, _ in output):
                output.append((start, start + length, name))
    return sorted(output)


def may_misspell(words, hint):
    """Whether some words sound like a known name without being spelled like it."""
    written, _ = known_names(hint)
    keys = {key: sound(key) for key in written if len(sound(key)) >= 3}
    for length in range(1, MAX_NAME_WORDS + 1):
        for start in range(len(words) - length + 1):
            if not words[start].text[:1].isupper():
                continue
            joined = text_key("".join(word.text for word in words[start:start + length]))
            if joined not in written and any(_alike(joined, key) for key in keys):
                return True
    return False


def _alike(heard, name):
    if heard.startswith(name) or name.startswith(heard):
        return 0  # A plural or a cut-off word is not a misspelling.
    a, b = sound(heard), sound(name)
    if a[:1] != b[:1]:
        return 0
    ratio = 2 * min(len(a), len(b)) / max(1, len(a) + len(b))
    if ratio < MIN_ALIKE:
        return 0
    ratio = SequenceMatcher(None, a, b, autojunk=False).ratio()
    return ratio if ratio >= MIN_ALIKE else 0


def respell(words, hinted, hint):
    """Return the words with known names respelled, and [before, after] for each change.

    `words` and `hinted` are transcript words with `text` and `source`.
    """
    written, heard = known_names(hint)
    changes = []  # (first, last, new texts)
    matcher = SequenceMatcher(None, [text_key(w.text) for w in words], [text_key(w.text) for w in hinted], autojunk=False)
    for tag, i, j, x, y in matcher.get_opcodes():
        if tag != "replace":
            continue
        taken = i
        for left, right, spelling in _names(hinted[x:y], written, heard):
            name, best = hinted[x + left:x + right], None
            for first in range(taken, j):
                if not words[first].text[:1].isupper():
                    continue
                for last in range(first + 1, min(j, first + MAX_NAME_WORDS) + 1):
                    if (words[first].source.start_us > name[-1].source.end_us + NEARBY_US
                            or words[last - 1].source.end_us < name[0].source.start_us - NEARBY_US):
                        continue
                    alike = _alike(text_key("".join(w.text for w in words[first:last])), text_key("".join(spelling)))
                    if alike and (best is None or alike > best[0]):
                        best = alike, first, last
            if best:
                _, first, last = best
                changes.append((first, last, spelling))
                taken = last
    output, position, report = [], 0, []
    for first, last, texts in changes:
        old = words[first:last]
        tail = re.search(r"(?:['’]s)?\W*$", old[-1].text).group()
        texts = [*texts[:-1], texts[-1] + tail]
        placed = _place(old, texts)
        if placed is None:
            continue
        output.extend(words[position:first])
        output.extend(placed)
        position = last
        report.append([" ".join(w.text for w in old), " ".join(texts)])
    return [*output, *words[position:]], report


def _place(old, texts):
    if len(old) == len(texts):
        return [word.model_copy(update={"text": text}) for word, text in zip(old, texts)]
    start, end = old[0].source.start_us, old[-1].source.end_us
    if len(texts) > 1 and end - start < SHORTEST_WORD_US * len(texts):
        return None
    if len(texts) > len(old):
        from uuid import UUID, uuid5
        ids = [old[0].id, *(uuid5(UUID(old[0].id), f"name:{index}").hex for index in range(1, len(texts)))]
    else:
        ids = [word.id for word in old[:len(texts)]]
    total, passed, output = sum(len(text) for text in texts), 0, []
    for text, word_id in zip(texts, ids):
        left = start + (end - start) * passed // total
        passed += len(text)
        output.append(old[0].model_copy(update={"id": word_id, "text": text,
            "source": Interval(start_us=left, end_us=start + (end - start) * passed // total)}))
    return output

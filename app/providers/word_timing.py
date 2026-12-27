"""Keep every good provider word time and repair only the bad ones.

Groq joins its own windows roughly every 148 seconds. Its two outputs fail differently there:

- The text loses endings ("I'm gonna" becomes "I gonna") and sometimes whole passages.
- The word track keeps them, but starts the first word of a phrase too early and can read the
  seconds around a join twice.

So the word track is the reading, and the text decides which words win where the track repeats itself.
An estimated time always stays between the measured times on either side of it.
"""
from bisect import bisect_left
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

from app.domain.speech import text_key

# Below this share of usable measurements the track is not a basis for repair.
MIN_MEASURED = 0.85
MIN_WORD_US = 40_000
# Groq gives some words 20 ms. Captions are drawn in steps of 10 ms and cannot show less.
SHORTEST_WORD_US = 15_000
# A longer "word" is one that absorbed the silence beside it. Measured on a 91-minute stream.
MAX_WORD_US = 2_000_000
TRIMMED_WORD_US = 1_500_000
# Words without a usable time are placed only where they could have been spoken.
FASTEST_WORD_US = 80_000
LONGEST_SPREAD_US = 3_000_000
SPOKEN_WORD_US = 400_000
APOSTROPHES = "'’"


@dataclass(frozen=True)
class TimedWord:
    text: str
    start_us: int
    end_us: int
    confidence: float | None = None
    measured: bool = True


@dataclass(frozen=True)
class RepairedTrack:
    words: list[TimedWord]
    adjusted: int  # A measured end with an onset moved to the end of the previous word.
    estimated: int  # Placed between measured neighbours.
    omitted: int  # Second readings of the same moment, and words with no room to have been spoken.


def _us(seconds):
    return round(seconds * 1_000_000)


def share_time(texts, start, end, *, confidence=None):
    """Divide a measured interval by word length."""
    weights = [max(1, len(text_key(text))) for text in texts]
    total, passed, output = sum(weights), 0, []
    for text, weight in zip(texts, weights):
        left = start + (end - start) * passed // total
        passed += weight
        output.append(TimedWord(text, left, start + (end - start) * passed // total, confidence, False))
    return output


def _entries(words, duration_us):
    output = []
    for word in words:
        texts = [text for text in word.word.split() if text_key(text)]
        start, end = _us(word.start), _us(word.end)
        if end > duration_us:
            # A last word can run past the audio. Its onset is only useful if most of it was heard.
            end = duration_us if 2 * (duration_us - start) >= end - start else start
        if not texts:
            continue  # Punctuation or a music note on its own is not a spoken word.
        confidence = word.confidence if word.confidence is not None else word.probability
        if len(texts) == 1:
            output.append(TimedWord(texts[0], start, end, confidence, end > start))
        else:
            output.extend(share_time(texts, start, max(start, end), confidence=confidence))
    return output


def _same_word(word, token):
    if text_key(word) == text_key(token):
        return True
    # The text side of a join loses everything after the apostrophe.
    for mark in APOSTROPHES:
        if mark in word and text_key(word.split(mark)[0]) == text_key(token):
            return True
    return False


def _in_text(entries, tokens):
    """Mark the entries that the text also contains."""
    found = [False] * len(entries)
    matcher = SequenceMatcher(None, [text_key(e.text) for e in entries], [text_key(t) for t in tokens], autojunk=False)
    for tag, i, j, x, y in matcher.get_opcodes():
        if tag == "equal":
            found[i:j] = [True] * (j - i)
        elif tag == "replace" and j - i == y - x:
            for k in range(j - i):
                found[i + k] = _same_word(entries[i + k].text, tokens[x + k])
    return found


def _forward(entries, indexes):
    """The longest run of entries whose ends move forward."""
    tails, ends, previous = [], [], {}
    for index in indexes:
        end = entries[index].end_us
        at = bisect_left(ends, end)
        previous[index] = tails[at - 1] if at else None
        tails[at:at + 1] = [index]
        ends[at:at + 1] = [end]
    chain, index = [], tails[-1] if tails else None
    while index is not None:
        chain.append(index)
        index = previous[index]
    return chain[::-1]


def _trim(entry):
    """Take the absorbed silence off an overlong word.

    Second readings of the same seconds put such a word at its end, because the silence before it was
    counted in. Only the last word of a sentence runs on into the silence after it.
    """
    if entry.end_us - entry.start_us <= MAX_WORD_US:
        return entry
    if entry.text.rstrip("\"'”’)").endswith((".", "?", "!", "।", "…")):
        return replace(entry, end_us=entry.start_us + TRIMMED_WORD_US, measured=False)
    return replace(entry, start_us=entry.end_us - TRIMMED_WORD_US, measured=False)


def _place(output, texts, following, duration_us):
    """Fit words without a usable time between the last kept word and the following one."""
    left = output[-1].end_us if output else 0
    right = max(left, following.start_us) if following else duration_us
    room = SPOKEN_WORD_US * len(texts)
    if following is None:
        right = min(right, left + room)
    elif not output:
        left = max(left, right - room)
    if right - left >= FASTEST_WORD_US * len(texts):
        output.extend(share_time(texts, left, right))
        return following, 0
    # Neighbouring phrases overlap here. Spread the words over the shortest stretch that can hold them.
    end = max(following.end_us, left) if following else left
    for count in range(1, len(output) + 1):
        before = output[-count:]
        start = before[0].start_us
        if end - start > LONGEST_SPREAD_US:
            break
        every = [*(word.text for word in before), *texts, *([following.text] if following else [])]
        if end - start >= FASTEST_WORD_US * len(every):
            placed = share_time(every, start, end)
            output[-count:] = placed[:-1] if following else placed
            return (placed[-1] if following else None), 0
    return following, len(texts)


def repair_words(words, text, duration_us):
    """Return a RepairedTrack in strict source order, or None if the track cannot be trusted."""
    tokens = [token for token in text.split() if text_key(token)]
    entries = _entries(words, duration_us)
    if not entries or not tokens:
        return None
    found = _in_text(entries, tokens)
    timed = [entry.end_us > entry.start_us for entry in entries]
    anchors = _forward(entries, [i for i in range(len(entries)) if found[i] and timed[i]])
    # Words that only the word track has are kept where the anchors leave their moment free.
    chain, floor, position = [], 0, 0
    for anchor in [*anchors, None]:
        ceiling = entries[anchor].start_us if anchor is not None else duration_us
        stop = anchor if anchor is not None else len(entries)
        free = [i for i in range(position, stop) if not found[i] and timed[i]
                and 2 * (min(entries[i].end_us, max(floor, ceiling)) - max(entries[i].start_us, floor))
                >= entries[i].end_us - entries[i].start_us]
        chain.extend(_forward(entries, free))
        if anchor is not None:
            chain.append(anchor)
            floor, position = entries[anchor].end_us, anchor + 1
    if (sum(entries[i].measured for i in chain) < MIN_MEASURED * len(entries)
            or sum(found) < MIN_MEASURED * len(tokens)):
        return None

    output, adjusted, omitted, position, squeezed = [], 0, 0, 0, []
    for index in [*chain, None]:
        run = range(position, index if index is not None else len(entries))
        texts = [entries[i].text for i in run if found[i]]
        omitted += len(run) - len(texts)
        texts, squeezed = [*squeezed, *texts], []
        entry = None
        if index is not None:
            position = index + 1
            entry = _trim(entries[index])
            if output and entry.start_us < output[-1].end_us:
                adjusted += 1
                entry = replace(entry, start_us=output[-1].end_us)
        if texts:
            entry, left_out = _place(output, texts, entry, duration_us)
            omitted += left_out
        if entry is None:
            continue
        if entry.end_us - entry.start_us < MIN_WORD_US and output:
            # The previous word swallowed this one. Give back enough to show it.
            last, cut = output[-1], entry.end_us - MIN_WORD_US
            if last.end_us > cut and cut - last.start_us >= MIN_WORD_US:
                output[-1], entry = replace(last, end_us=cut), replace(entry, start_us=cut)
        if entry.end_us - entry.start_us >= SHORTEST_WORD_US:
            output.append(entry)
        else:
            squeezed.append(entry.text)
    return RepairedTrack(output, adjusted, sum(not word.measured for word in output), omitted)

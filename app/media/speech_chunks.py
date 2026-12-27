"""Bounded source windows, occurrence-aware merging and explicit coverage gaps."""
from difflib import SequenceMatcher
from uuid import UUID, uuid5

from app.domain.speech import CoverageGap, SpeechCoverage
from app.domain.timeline import Interval, Transcript, Word
from app.media.errors import MediaError
from app.media.speech_audio import WAV_HEADER_BUDGET
from app.providers.speech_normalization import text_key
from app.providers.word_timing import SHORTEST_WORD_US, share_time

CHUNK_VERSION = "speech-chunks-v1"
MERGE_VERSION = "speech-occurrence-merge-v3"
MAX_BOUNDARY_PAIRS = 250_000
# Two readings of one seam must share this many words, each within a second, before one can replace the other.
MIN_SEAM_ANCHORS = 2
SEAM_TOLERANCE_US = 1_000_000
# Neighbouring words from two readings that only touch are not a disagreement.
TOUCHING_US = 200_000
# One chunk without word times does not cost a long video all of its own.
MAX_ESTIMATED_SHARE = 0.2


def plan_chunks(duration_us, limits):
    values = (duration_us, limits.max_duration_us, limits.max_audio_bytes, limits.max_chunks)
    if any(type(v) is not int or v <= 0 for v in values) or not 1 <= limits.max_chunks <= 128 or type(limits.overlap_us) is not int or limits.overlap_us < 0:
        raise MediaError("transcription_limits", "Invalid local transcription limits.", stage="transcription")
    byte_duration = ((limits.max_audio_bytes - WAV_HEADER_BUDGET) // 2) * 1_000_000 // 16_000
    window = min(limits.max_duration_us, byte_duration)
    if window < 1000:
        raise MediaError("transcription_limits", "The audio budget is too small for transcription.", stage="transcription")
    overlap = min(limits.overlap_us, window // 4)
    count = 1 if duration_us <= window else 1 + (duration_us - window + window - overlap - 1) // (window - overlap)
    if count > limits.max_chunks:
        raise MediaError("transcription_too_many_chunks", "This recording exceeds the local transcription chunk budget.", stage="transcription")
    return [Interval(start_us=i * (window - overlap), end_us=min(duration_us, i * (window - overlap) + window)) for i in range(count)]


def tail_repair_window(chunk, following, overlap_us):
    """Put an unmeasured ending inside a short request with audio on both sides."""
    if not chunk.has_only_boundary_conflicts:
        return None
    window, after = chunk.source_interval, following.source_interval
    tail = next((g.interval for g in chunk.coverage.gaps if g.interval.end_us == window.end_us), None)
    if tail is None or tail.start_us >= after.start_us:
        return None
    start = max(window.start_us + 1, tail.start_us - overlap_us)
    end = min(after.end_us - 1, window.end_us + overlap_us)
    if end <= window.end_us or end - start > window.end_us - window.start_us:
        return None
    return Interval(start_us=start, end_us=end)


def union(intervals):
    output = []
    for interval in sorted(intervals, key=lambda i: (i.start_us, i.end_us)):
        if output and interval.start_us <= output[-1].end_us:
            output[-1] = Interval(start_us=output[-1].start_us, end_us=max(output[-1].end_us, interval.end_us))
        else:
            output.append(interval)
    return output


def complement(interval, intervals):
    result, cursor = [], interval.start_us
    for part in union(intervals):
        if part.start_us > cursor:
            result.append(Interval(start_us=cursor, end_us=part.start_us))
        cursor = part.end_us
    if cursor < interval.end_us:
        result.append(Interval(start_us=cursor, end_us=interval.end_us))
    return result


def coverage_for(interval, chunks, conflicts):
    partials = [c for c in chunks if c.has_only_boundary_conflicts]
    complete = [c.source_interval for c in chunks if c.outcome in {"speech", "no_speech"}]
    analyzed = union(complete + [c.source_interval for c in partials])
    gaps = [CoverageGap(interval=i, reason="untranscribed") for i in complement(interval, analyzed)]
    unmeasured = complement(interval, complete + [i for c in partials for i in c.coverage.covered_intervals])
    disputed = list(conflicts)
    for chunk in partials:
        for gap in chunk.coverage.gaps:
            if gap.interval.end_us == chunk.source_interval.end_us:
                # A second measured window can supply missing tail audio. Actual
                # disagreements between observations still come from merge_chunks.
                disputed.extend(Interval(start_us=max(gap.interval.start_us, part.start_us),
                                         end_us=min(gap.interval.end_us, part.end_us))
                                for part in unmeasured if _overlap(gap.interval, part) > 0)
            else:
                disputed.append(gap.interval)
    gaps += [CoverageGap(interval=i, reason="boundary_conflict") for i in union(disputed)]
    gaps.sort(key=lambda g: g.interval.start_us)
    return SpeechCoverage(covered_intervals=complement(interval, [g.interval for g in gaps]), gaps=gaps)


def _overlap(a, b):
    return min(a.end_us, b.end_us) - max(a.start_us, b.start_us)


def _join(left, right):
    """Join timed occurrences. Text alone never proves two occurrences identical.

    Deduplicate only mutual, unique nearest timestamp matches, with substantial
    overlap and at most 250 ms midpoint disagreement. Keep all other readings;
    overlapping alternatives are review conflicts, not silently discarded words.
    Each tuple is (interval, text, original Word | None, distance from chunk edge).
    """
    if not left or not right:
        return left + right, []
    # Filter by actual end time: partial conflicts may include nested intervals.
    floor = min(item[0].start_us for item in right)
    tail = [(index, item) for index, item in enumerate(left) if item[0].end_us > floor]
    ceiling = max((item[0].end_us for _, item in tail), default=0)
    boundary = [(j, item) for j, item in enumerate(right) if item[0].start_us < ceiling]
    if len(tail) * len(boundary) > MAX_BOUNDARY_PAIRS:
        # Bound malformed/high-density boundary work as well as provider bytes.
        raise MediaError("transcription_boundary_limit", "Too many timing entries to merge this chunk boundary safely.", stage="transcription")
    candidates, overlaps = [], []
    for i, (a, a_text, _, _) in tail:
        for j, (b, b_text, _, _) in boundary:
            overlap = _overlap(a, b)
            if overlap <= 0:
                continue
            overlaps.append((i, j, Interval(start_us=max(a.start_us, b.start_us), end_us=min(a.end_us, b.end_us))))
            distance = abs((a.start_us + a.end_us) - (b.start_us + b.end_us))
            key = text_key(a_text)
            if key and key == text_key(b_text) and overlap * 2 >= min(a.end_us - a.start_us, b.end_us - b.start_us) and distance <= 500_000:
                candidates.append((i, j, distance))
    best_left, best_right = {}, {}
    for i, j, distance in candidates:
        best_left.setdefault(i, []).append((distance, j))
        best_right.setdefault(j, []).append((distance, i))

    def unique_best(options):
        ordered = sorted(options)
        return ordered[0][1] if len(ordered) == 1 or ordered[0][0] < ordered[1][0] else None

    matches = {(i, j) for i, options in best_left.items() if (j := unique_best(options)) is not None
               and unique_best(best_right[j]) == i}
    ordered = sorted(matches)
    if any(b[1] <= a[1] for a, b in zip(ordered, ordered[1:])):
        matches = set()  # ambiguous order: preserve both readings for review
    matched_left, matched_right = {i for i, _ in matches}, {j for _, j in matches}
    conflicts = [interval for i, j, interval in overlaps if (i, j) not in matches
                 and not (i in matched_left and j in matched_right)]
    # Prefer the observation farther from its chunk edge (less likely truncated).
    # Preserve that original occurrence ID/timing; never average or invent timing.
    replacements = {i: right[j] for i, j in matches if right[j][3] > left[i][3]}
    combined = [replacements.get(i, item) for i, item in enumerate(left)] + [item for j, item in enumerate(right) if j not in matched_right]
    combined.sort(key=lambda item: (item[0].start_us, item[0].end_us))
    return combined, conflicts


def _separate(items, first, last):
    """Give words that touch across a seam a clean edge."""
    for index in range(max(1, first), min(last, len(items))):
        (a, a_text, a_word, a_edge), (b, b_text, b_word, b_edge) = items[index - 1], items[index]
        if b.start_us >= a.end_us:
            continue
        if b.start_us - a.start_us >= SHORTEST_WORD_US:
            a = Interval(start_us=a.start_us, end_us=b.start_us)
        elif b.end_us - a.end_us >= SHORTEST_WORD_US:
            b = Interval(start_us=a.end_us, end_us=b.end_us)
        items[index - 1] = (a, a_text, a_word.model_copy(update={"source": a}), a_edge)
        items[index] = (b, b_text, b_word.model_copy(update={"source": b}), b_edge)
    return items


def _join_seam(left, right):
    """Read a seam once: the left chunk up to a word both chunks heard, then the right chunk.

    Returns None when the readings share too little to show where they line up.
    """
    if any(item[2] is None for item in (*left[-1:], *right[:1])):
        return None
    floor, ceiling = right[0][0].start_us, max(item[0].end_us for item in left[-200:])
    first = next((i for i, item in enumerate(left) if item[0].end_us > floor), len(left))
    a, b = left[first:], [item for item in right if item[0].start_us < ceiling]
    if len(a) * len(b) > MAX_BOUNDARY_PAIRS:
        return None
    blocks = SequenceMatcher(None, [text_key(item[1]) for item in a], [text_key(item[1]) for item in b],
                             autojunk=False).get_matching_blocks()

    def middle(item):
        return (item[0].start_us + item[0].end_us) // 2

    anchors = [(block.a + k, block.b + k) for block in blocks for k in range(block.size)
               if text_key(a[block.a + k][1]) and abs(middle(a[block.a + k]) - middle(b[block.b + k])) <= SEAM_TOLERANCE_US]
    if len(anchors) < MIN_SEAM_ANCHORS:
        return None
    i, j = min(anchors, key=lambda pair: abs(2 * middle(a[pair[0]]) - floor - ceiling))
    kept = max(a[i], b[j], key=lambda item: item[3])  # The reading farther from its own chunk edge.
    joined = [*left[:first + i], kept, *right[j + 1:]]
    if any(y[0].start_us < x[0].start_us for x, y in zip(joined[max(0, first + i - 1):], joined[first + i:first + i + 2])):
        return None
    return _separate(joined, first + i, first + i + 2)


def _estimated_words(chunk):
    """Divide each measured phrase between its words, by length."""
    transcript, words = chunk.transcript, []
    for span, text in zip(transcript.segments, transcript.segment_texts):
        for word in share_time([t for t in text.split() if text_key(t)], span.start_us, span.end_us):
            if word.end_us - word.start_us < SHORTEST_WORD_US:
                return None
            words.append(Word(id=uuid5(UUID(chunk.id), f"estimated:{len(words)}").hex, text=word.text,
                              source=Interval(start_us=word.start_us, end_us=word.end_us)))
    return words


def merge_chunks(chunks, *, analysis_id, source_asset_id):
    transcripts = [c.transcript for c in chunks if c.transcript]
    if not transcripts:
        return None, [], []
    word_timing = all(t.timing_granularity == "word" for t in transcripts)
    warnings, conflicts, items, estimates = [], [], [], {}
    coarse = [c for c in chunks if c.transcript and c.transcript.timing_granularity != "word"]
    if coarse and (sum(len(c.transcript.text.split()) for c in coarse)
                   <= MAX_ESTIMATED_SHARE * sum(len(t.text.split()) for t in transcripts)):
        estimates = {c.id: _estimated_words(c) for c in coarse}
        word_timing = all(estimates.values())
        if word_timing:
            warnings.append("Part of the transcript has only phrase timing. Its word times are estimated within each phrase.")
    languages = {t.language for t in transcripts}
    if len(languages) > 1:
        warnings.append("Chunks report multiple languages; original language labels remain on each chunk.")
    if not word_timing:
        warnings.append("Some chunks have only segment timing; the combined transcript uses phrase timing without word highlighting.")
    for chunk in chunks:
        transcript = chunk.transcript
        if transcript is None:
            continue
        if transcript.timing_granularity == "word" or word_timing:
            next_items = [(w.source, w.text, w if word_timing else None) for w in estimates.get(chunk.id) or transcript.words]
        else:
            next_items = [(i, text, None) for i, text in zip(transcript.segments, transcript.segment_texts)]
        next_items = [(*item, min(item[0].start_us - chunk.source_interval.start_us,
                                 chunk.source_interval.end_us - item[0].end_us)) for item in next_items]
        joined, gaps = _join(items, next_items)
        if gaps and (seam := _join_seam(items, next_items)):
            joined, gaps = seam, []
        elif gaps and word_timing and sum(gap.end_us - gap.start_us for gap in gaps) <= TOUCHING_US:
            joined, gaps = _separate(joined, 1, len(joined)), []
        items = joined
        conflicts.extend(gaps)
    if conflicts:
        warnings.append("Chunk boundary readings disagree or have ambiguous timing. Both readings are retained; review the marked gaps.")
    transcript = Transcript(id=uuid5(UUID(analysis_id), "transcript").hex, asset_id=source_asset_id,
        language=next(iter(languages)) if len(languages) == 1 else "mul",
        timing_granularity="word" if word_timing else "segment", text=" ".join(item[1] for item in items),
        words=[item[2] for item in items] if word_timing else [],
        segments=[] if word_timing else [item[0] for item in items],
        segment_texts=[] if word_timing else [item[1] for item in items])
    return transcript, union(conflicts), warnings

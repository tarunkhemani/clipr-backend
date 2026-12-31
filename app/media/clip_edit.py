"""Map a reviewed interval onto saved shots and measured caption occurrences."""
from app.domain.hashing import digest
from app.domain.timeline import CaptionCue, Interval, SequenceItem
from app.media.captions import entries_from_transcript, group_words, track_from_entries
from app.media.framing_regions import crop_at


def shifted_interval(start, end, origin):
    return Interval(start_us=start - origin, end_us=end - origin)


def _shift_crop(keys, shift, duration):
    if not keys or shift == 0 and keys[-1].time_us < duration:
        return keys
    inside = [key.model_copy(update={"time_us": key.time_us - shift})
              for key in keys if shift <= key.time_us < shift + duration]
    if shift > keys[0].time_us and (not inside or inside[0].time_us):
        inside.insert(0, crop_at(keys, shift))
    if not inside:
        return [crop_at(keys, shift)]
    # Preserve interpolation through a key just outside the new end.
    if duration > 1 and shift + duration - 1 < keys[-1].time_us and (
            not inside or inside[-1].time_us < duration - 1):
        inside.append(crop_at(keys, shift + duration - 1).model_copy(update={"time_us": duration - 1}))
    return inside


def _shift_regions(regions, shift, duration):
    result = []
    for region in regions:
        start, end = max(region.timeline.start_us, shift), min(region.timeline.end_us, shift + duration)
        if start < end:
            result.append(region.model_copy(update={"timeline": shifted_interval(start, end, shift)}))
    return result


def rebase_shot(item, source, origin):
    shift, duration = source.start_us - item.source.start_us, source.end_us - source.start_us
    override = item.framing_override
    if override:
        regions = _shift_regions(override.regions, shift, duration)
        if override.mode == "region" and not regions:
            # The resolved crop still applies. There is no surviving timed mark.
            override = override.model_copy(update={"mode": "manual", "crop": item.crop})
        override = override.model_copy(update={"crop": _shift_crop(override.crop, shift, duration), "regions": regions})
    return SequenceItem.model_validate({**item.model_dump(), "source": source,
        "timeline": shifted_interval(source.start_us, source.end_us, origin),
        "crop": _shift_crop(item.crop, shift, duration),
        "protected_regions": _shift_regions(item.protected_regions, shift, duration), "framing_override": override})


def reviewed_shots(automatic, source, sequence_id, asset_id):
    """Retain the captured composition where available, fitting newly exposed footage."""
    items = []
    cursor = source.start_us

    def fit(start, end, part):
        return SequenceItem(id=digest({"sequence": sequence_id, "source_part": part})[:32], asset_id=asset_id,
            source=Interval(start_us=start, end_us=end), timeline=shifted_interval(start, end, source.start_us), framing="fit")

    for item in automatic:
        start, end = max(item.source.start_us, source.start_us), min(item.source.end_us, source.end_us)
        if start < end:
            if cursor < start:
                items.append(fit(cursor, start, "before"))
            items.append(rebase_shot(item, Interval(start_us=start, end_us=end), source.start_us))
            cursor = end
    if cursor < source.end_us:
        part = "manual" if not automatic else "before" if source.end_us <= automatic[0].source.start_us else "after"
        items.append(fit(cursor, source.end_us, part))
    return items


def added_ids(sequence_id):
    """The items that `reviewed_shots` makes for seconds outside the captured clip, and where the clip's own shots lie."""
    return {digest({"sequence": sequence_id, "source_part": part})[:32]: neighbour for part, neighbour in (("before", "after"), ("after", "before"))}


def continued_crop(item, neighbour, *, at_end):
    """Show an added part exactly as the neighbouring shot is shown where they meet."""
    duration = item.timeline.end_us - item.timeline.start_us
    key = neighbour.crop and crop_at(neighbour.crop, neighbour.timeline.end_us - neighbour.timeline.start_us - 1 if at_end else 0)
    faces = [region.model_copy(update={"timeline": Interval(start_us=0, end_us=duration)})
             for region in neighbour.protected_regions if (region.role, region.origin) == ("face", "automatic")] if neighbour.panels else []
    return item.model_copy(update={"framing": neighbour.framing or "fill", "crop": [key] if key else [], "panels": neighbour.panels,
                                   "protected_regions": faces})


def saved_shots(items, previous, origin):
    corrections = {item.id: item for item in previous if item.framing_override}
    return [rebase_shot(corrections[item.id], item.source, origin)
            if item.id in corrections and item.source.start_us < corrections[item.id].source.end_us
            and corrections[item.id].source.start_us < item.source.end_us else item for item in items]


def caption_cues(track, sequence_id):
    return [CaptionCue(id=digest({"sequence": sequence_id, "cue": group.id})[:32],
                       text=group.text, timeline=group.timeline, word_ids=list(group.word_ids))
            for group in track.groups] if track else []


def _retain_word_cues(track, previous, sequence_id):
    owners = {word_id: cue for cue in previous for word_id in cue.word_ids}
    word_text = {}
    for cue in previous:
        if len(parts := cue.text.split()) == len(cue.word_ids):
            word_text.update(zip(cue.word_ids, parts))
    blocks, end = [], 0
    for group in track.groups:
        for word in group.words:
            owner = owners.get(word.id)
            if not blocks or (owner is not owners.get(blocks[-1][-1].id) and word.timeline.start_us >= end):
                blocks.append([])
                end = 0
            blocks[-1].append(word)
            end = max(end, word.timeline.end_us)

    cues = []
    for block in blocks:
        owned = {owners[word.id].id for word in block if word.id in owners}
        if not owned:
            for group in group_words(block, track.style):
                cues.append(CaptionCue(id=digest({"sequence": sequence_id, "cue": group.id})[:32],
                    text=group.text, timeline=group.timeline, word_ids=group.word_ids))
            continue
        parts, included = [], set()
        for word in block:
            if word.id in word_text or word.id not in owners:
                parts.append(word_text.get(word.id, word.text))
            elif owners[word.id].id not in included:
                parts.append(owners[word.id].text)
                included.add(owners[word.id].id)
        ids = [word.id for word in block]
        owner = owners.get(ids[0])
        identifier = (owner.id if len(owned) == 1 and all(word_id in owners for word_id in ids)
                      else digest({"sequence": sequence_id, "words": ids})[:32])
        cues.append(CaptionCue(id=identifier, text=" ".join(parts), word_ids=ids,
            timeline=Interval(start_us=block[0].timeline.start_us, end_us=max(word.timeline.end_us for word in block))))
    return cues


def retimed_cues(transcript, source, sequence_id, style, previous_source, previous):
    if transcript.timing_granularity == "none" or (transcript.timing_granularity == "segment" and not transcript.segment_texts):
        return []
    entries = [entry for entry in entries_from_transcript(transcript)
               if entry["start_us"] < source.end_us and entry["end_us"] > source.start_us]
    if not entries:
        return []
    track = track_from_entries(entries, source.end_us - source.start_us, style=style, source_start_us=source.start_us)
    if not previous:
        return caption_cues(track, sequence_id)
    if transcript.timing_granularity == "word":
        return _retain_word_cues(track, previous, sequence_id)

    cues, old = [], iter(previous)
    prior = next(old, None)
    for entry, cue in zip(entries, caption_cues(track, sequence_id), strict=True):
        while prior and prior.timeline.end_us + previous_source.start_us <= entry["start_us"]:
            prior = next(old, None)
        parts = []
        while prior and prior.timeline.start_us + previous_source.start_us < entry["end_us"]:
            parts.append(prior)
            prior = next(old, None)
        if not parts:
            cues.append(cue)
            continue
        # A reviewed phrase may have several display cues. Preserve their
        # internal edges on the source clock when the cut moves around them.
        for i, part in enumerate(parts):
            start = entry["start_us"] if i == 0 else previous_source.start_us + part.timeline.start_us
            end = entry["end_us"] if i == len(parts) - 1 else previous_source.start_us + part.timeline.end_us
            start, end = max(source.start_us, start), min(source.end_us, end)
            if start < end:
                cues.append(part.model_copy(update={"timeline": shifted_interval(start, end, source.start_us)}))
    return cues

import os
import json
import re
import time
from app.providers.text_generation import generate_text
from app.providers.model_output import clip_choices, validated_generate
from app.domain.dialogue import ending
from app.domain.timeline import Interval
from audio_analyzer import (
    DialogueAudioEvidence,
    analyze_audio,
    score_window_energy,
    score_window_speech_rate,
    score_window_keywords,
    pause_score_for_window,
)



# ─────────────────────────────────────────────
# SENTENCE BOUNDARY WINDOWING
# The core fix for mid-sentence cuts
# ─────────────────────────────────────────────

def create_sentence_boundary_windows(
    segments:     list,
    min_duration: float = 25.0,
    max_duration: float = 88.0,
) -> list:
    """
    Creates clip windows that ALWAYS start and end at sentence boundaries.
    This is the fundamental fix for mid-sentence cuts.

    Instead of sliding fixed-size windows (which cut anywhere),
    we only consider windows that align with Whisper's segment boundaries.
    Every candidate clip starts at the beginning of a sentence
    and ends at the end of a sentence.
    """
    windows = []
    n       = len(segments)

    for i in range(n):
        cumulative_text = []
        start_time      = segments[i]["start"]

        for j in range(i, n):
            seg           = segments[j]
            end_time      = seg["end"]
            duration      = end_time - start_time
            cumulative_text.append(seg["text"].strip())

            if duration < min_duration:
                continue
            if duration > max_duration:
                break

            combined_text = " ".join(cumulative_text)
            word_count    = len(combined_text.split())

            # Skip windows with too few words
            if word_count < 40:
                continue

            windows.append({
                "start":         start_time,
                "end":           end_time,
                "duration":      round(duration, 2),
                "text":          combined_text,
                "first_segment": segments[i]["text"].strip(),
                "last_segment":  seg["text"].strip(),
                "word_count":    word_count,
                "start_seg_idx": i,
                "end_seg_idx":   j,
            })

    return windows


def create_dialogue_windows(dialogue, options, *, min_words=40):
    if dialogue.untimed_text:
        return []
    units = dialogue.units
    windows = []
    for i, first in enumerate(units):
        section = dialogue.coverage_sections[i]
        if section is None or not first.start_clear:
            continue
        start = first.source.start_us
        parts = []
        for j in range(i, len(units)):
            last = units[j]
            if dialogue.coverage_sections[j] != section or last.source.start_us - start >= options.max_duration_us:
                break
            parts.append(last.text)
            end = last.source.end_us
            if not last.end_clear or not options.min_duration_us <= end - start <= options.max_duration_us:
                continue
            combined = " ".join(parts)
            word_count = len(combined.split())
            if word_count < min_words:
                continue
            windows.append({
                "start": start / 1_000_000, "end": end / 1_000_000,
                "start_us": start, "end_us": end, "duration": (end - start) / 1_000_000,
                "text": combined, "first_segment": first.text, "last_segment": last.text,
                "word_count": word_count, "start_seg_idx": i, "end_seg_idx": j,
            })
    return windows


def openings_of_same_exchange(dialogue, left, right):
    earlier, later = sorted((left["start_seg_idx"], right["start_seg_idx"]))
    return (left["end_us"] == right["end_us"] and later == earlier + 1
            and ending(dialogue.units[earlier].text) in {"?", "？", "؟"})


# ─────────────────────────────────────────────
# HOOK QUALITY SCORING
# First sentence determines if viewer keeps watching
# ─────────────────────────────────────────────

HOOK_PATTERNS = [
    # Extremely high weight — proven viral openers
    (r"you won.t believe",          10),
    (r"nobody talks about",         10),
    (r"they don.t want you to know", 10),
    (r"i was wrong about",           9),
    (r"the truth about",             9),
    (r"most people don.t",           9),
    (r"what nobody tells you",       9),
    (r"this changed everything",     8),
    (r"did you know",                8),
    (r"here.s the thing",            7),
    (r"let me tell you something",   7),
    (r"i can.t believe",             7),
    (r"the real reason",             8),
    (r"here.s what happened",        6),
    (r"i.m going to be honest",      7),
    (r"the problem is",              6),
    (r"what if i told you",          8),
    (r"this is insane",              7),
    (r"stop doing this",             7),
    (r"you need to hear this",       8),
    # Numbers / statistics as openers
    (r"^\s*\d+[\.,]?\d*\s*(%|percent|million|billion|thousand|x )", 7),
    (r"\b\d+\s*(percent|%)\b",      6),
    # Questions as openers (engages curiosity)
    (r"\?",                          4),
    # Imperative statements
    (r"^(stop|never|always|don.t|do this|try this)", 5),
    # Story openers
    (r"^(so |one day |last (week|year|month)|it was )", 4),
    (r"i (never|always|used to|couldn.t)",  5),
]


def score_hook(first_sentence: str) -> float:
    """Score the opening sentence of a clip for viral potential."""
    text  = first_sentence.lower().strip()
    score = 0.0
    for pattern, weight in HOOK_PATTERNS:
        if re.search(pattern, text):
            score += weight
    # Length penalty — very short openers are usually weak
    if len(text.split()) < 5:
        score *= 0.5
    return min(round(score, 2), 10.0)


# ─────────────────────────────────────────────
# ENDING QUALITY SCORING
# Last sentence determines if viewer shares
# ─────────────────────────────────────────────

ENDING_PATTERNS = [
    # Strong conclusive endings
    (r"(that.s why|that.s the reason|which is why)",   8),
    (r"(and that.s|so that.s)",                         7),
    (r"(the bottom line|bottom line is)",               8),
    (r"(at the end of the day)",                        6),
    (r"(i.ll never forget|i never forgot)",             7),
    (r"(turns out|it turns out)",                       7),
    (r"(changed my|changed everything|changed my life)", 8),
    (r"(you should|you need to|you have to)",           6),
    (r"(the lesson|what i learned|lesson here)",        7),
    (r"(remember (this|that)|never forget)",            6),
    # Punchlines / twists
    (r"(and then|but then|except)",                     4),
    (r"(the twist|the catch|the secret)",               7),
    (r"(fired|quit|left|walked out)",                   6),
    # Open loops that make people comment
    (r"(what do you think|let me know|comment below)",  5),
    (r"(follow for more|stay tuned|part two)",          4),
    # Quotable final lines
    (r"(million|billion|thousand) (dollars|people|views)", 6),
]

WEAK_ENDINGS = [
    r"\band\s*$",
    r"\bbut\s*$",
    r"\bso\s*$",
    r"\bthe\s*$",
    r"\ba\s*$",
    r"\bof\s*$",
    r"\bwith\s*$",
    r",\s*$",
]


def score_ending(last_sentence: str) -> float:
    """Score the closing sentence of a clip."""
    text  = last_sentence.lower().strip()
    score = 3.0  # Base score

    for pattern, weight in ENDING_PATTERNS:
        if re.search(pattern, text):
            score += weight

    # Penalize weak trailing words
    for pattern in WEAK_ENDINGS:
        if re.search(pattern, text):
            score -= 4.0
            break

    # Reward complete sentences ending with punctuation
    if text.endswith((".", "!", "?")):
        score += 2.0

    return min(max(round(score, 2), 0.0), 10.0)


# ─────────────────────────────────────────────
# ENERGY TRAJECTORY
# Best clips BUILD energy, not just have high energy
# ─────────────────────────────────────────────

def score_energy_trajectory(energy_timeline: list, start: float, end: float) -> float:
    """
    Checks if energy BUILDS through the clip (more engaging).
    Compares energy in first third vs last third.
    A clip that builds to a peak is more satisfying than flat high energy.
    """
    duration      = end - start
    first_third_end  = start + duration * 0.33
    last_third_start = start + duration * 0.67

    first_energy = score_window_energy(energy_timeline, int(start), int(first_third_end))
    last_energy  = score_window_energy(energy_timeline, int(last_third_start), int(end))

    if first_energy == 0:
        return 5.0  # Neutral if no data

    # Building energy = positive score
    trajectory = last_energy - first_energy
    # Normalize to 0-10
    return min(max(round(5.0 + trajectory * 5, 2), 0.0), 10.0)


# ─────────────────────────────────────────────
# TOPIC COHERENCE
# Clip should stay on one topic
# ─────────────────────────────────────────────

def score_coherence(window_text: str) -> float:
    """
    Rough coherence score based on topic consistency.
    Penalize clips that seem to jump between very different topics.
    Uses simple heuristic: if topic-shift words appear, reduce score.
    """
    text             = window_text.lower()
    topic_shift_words = ["anyway", "by the way", "moving on", "next topic",
                         "on another note", "speaking of which", "so yeah"]
    shifts = sum(1 for w in topic_shift_words if w in text)
    return max(0.0, 10.0 - shifts * 3.0)


# ─────────────────────────────────────────────
# INFORMATION DENSITY
# More information per second = more engaging
# ─────────────────────────────────────────────

def score_information_density(window: dict) -> float:
    """Words per second as a proxy for information density."""
    wps = window["word_count"] / max(window["duration"], 1)
    # Optimal range: 2.0-3.5 WPS for YouTube content
    if 2.0 <= wps <= 3.5:
        return 10.0
    elif wps < 2.0:
        return max(0.0, wps * 5.0)
    else:
        return max(0.0, 10.0 - (wps - 3.5) * 2.0)


# ─────────────────────────────────────────────
# COMPLETE WINDOW SCORING
# ─────────────────────────────────────────────

def score_window(
    window:         dict,
    segments:       list,
    audio_data:     dict | None,
) -> dict:
    """
    Rank a window using transcript cues and the captured selector's weights.
    """
    start = window["start"]
    end   = window["end"]

    hook_score = score_hook(window["first_segment"])
    ending_score = score_ending(window["last_segment"])
    keyword_score, matched_keywords = score_window_keywords(segments, start, end)
    coherence_score = score_coherence(window["text"])
    text_scores = {"hook_score": round(hook_score, 2), "ending_score": round(ending_score, 2),
                   "keyword_score": round(keyword_score, 2), "keywords_found": matched_keywords,
                   "coherence_score": round(coherence_score, 2)}

    if audio_data is None:
        # Current shortlist weights use transcript cues. Audio is available for
        # review after sorting and deduplication.
        combined = (hook_score * .22 + ending_score * .15 + keyword_score * .18 + coherence_score * .08) / .63
        return {**window, **text_scores, "combined_score": round(combined, 3)}

    energy_timeline = audio_data.get("energy_timeline", [])
    speech_windows = audio_data.get("speech_windows", [])
    audio_available = audio_data.get("available", False)
    energy_score = score_window_energy(energy_timeline, int(start), int(end)) * 10 \
                   if audio_available else 5.0
    trajectory_score = score_energy_trajectory(energy_timeline, start, end) \
                       if audio_available else 5.0
    speech_score = score_window_speech_rate(speech_windows, int(start), int(end)) * 10 \
                   if audio_available else 5.0
    density_score = score_information_density(window)

    # Preserve the weighted score for captured older jobs.
    combined = (
        hook_score       * 0.22 +
        ending_score     * 0.15 +
        keyword_score    * 0.18 +
        energy_score     * 0.12 +
        trajectory_score * 0.10 +
        speech_score     * 0.08 +
        coherence_score  * 0.08 +
        density_score    * 0.07
    )

    return {
        **window,
        **text_scores,
        "combined_score":   round(combined, 3),
        "energy_score":      round(energy_score, 2),
        "trajectory_score":  round(trajectory_score, 2),
        "speech_score":      round(speech_score, 2),
        "density_score":     round(density_score, 2),
    }


# ─────────────────────────────────────────────
# GEMINI FINAL SELECTION
# ─────────────────────────────────────────────

SELECTION_PROMPT = """You are a world-class viral content strategist who has helped 50+ creators reach 1M+ subscribers.

I have pre-analyzed a YouTube video transcript and scored {count} clip candidates using 8 signals: hook quality, ending quality, audio energy, energy trajectory, viral keywords, speech rate, topic coherence, and information density.

SELECT THE BEST 5 CLIPS that will genuinely go viral on YouTube Shorts, Instagram Reels, and TikTok.

CRITICAL REQUIREMENTS:
1. The clip MUST start with a sentence that grabs attention in 3 seconds or less
2. The clip MUST end at a complete thought — never mid-sentence, never trailing off
3. The clip must make complete sense WITHOUT watching the full video
4. Someone must feel compelled to share, comment, or save it

WHAT MAKES CLIPS ACTUALLY GO VIRAL:
- Unexpected revelation ("turns out everything we knew was wrong")
- Strong emotional reaction (anger, inspiration, shock, humor)
- Relatability ("this is exactly what happened to me")
- Quotable ending people want to screenshot
- A clear villain, hero, or conflict
- Specific numbers or facts that feel unbelievable but are true
- A story with a twist

ACTIVELY AVOID:
- Clips that start with "and", "but", "so", "um", "uh", "also"
- Clips that end with a question someone else is asking
- Clips requiring context from earlier in the video
- Technical explanations with no emotional hook
- Clips where nothing is resolved

CANDIDATES (pre-scored, best first):
{candidates}

IMPORTANT: The timestamps I give you are ALREADY aligned to sentence boundaries. Use them EXACTLY as given — do not adjust timestamps. Adjusting will cause mid-sentence cuts.

Respond ONLY with valid JSON array. No markdown. No explanation.

[
  {{
    "clip_number": 1,
    "start_time": 45.0,
    "end_time": 98.0,
    "title": "6-word punchy title in ALL CAPS",
    "hook": "The exact first sentence — why it stops the scroll",
    "why_viral": "Specific emotion triggered + why people will share",
    "viral_score": 9,
    "content_type": "story|revelation|opinion|fact|humor|conflict|motivation"
  }}
]

viral_score: 1-10. Be honest — only include clips you'd personally share.
Aim for diverse content_types for maximum audience reach.
"""


def format_candidates(candidates: list, dialogue=None, *, full_cuts=False) -> str:
    """Format top candidates for Gemini prompt."""
    lines = []
    for i, c in enumerate(candidates, 1):
        kw = ", ".join(c["keywords_found"][:5]) if c["keywords_found"] else "none"
        timestamps = (f"{c['start']:.6f}s → {c['end']:.6f}s" if dialogue
                      else f"{c['start']:.1f}s → {c['end']:.1f}s")
        text_label = "CUT EXCERPT" if dialogue else "FULL TEXT"
        excerpt = c["text"]
        if not full_cuts and len(excerpt) > 400:
            excerpt = excerpt[:400] + "..."
        legacy_audio_scores = (f"Energy: {c['energy_score']:.1f}/10 | Trajectory: {c['trajectory_score']:.1f}/10 | "
                               if "audio_evidence" not in c else "")
        lines.append(
            f"CANDIDATE {i} | Score: {c['combined_score']:.2f}\n"
            f"  Time: {timestamps} ({c['duration']:.0f}s)\n"
            f"  Hook: {c['hook_score']:.1f}/10 | "
            f"Ending: {c['ending_score']:.1f}/10 | "
            f"{legacy_audio_scores}"
            f"Keywords: {c['keyword_score']:.1f}/10\n"
            f"  Keywords found: {kw}\n"
            f"  OPENS WITH: \"{c['first_segment'][:120]}\"\n"
            f"  CLOSES WITH: \"{c['last_segment'][:120]}\"\n"
            f"  {text_label}: {excerpt}\n"
        )
        if "audio_evidence" in c:
            lines.append(format_audio_evidence(c["audio_evidence"], c["end_us"] - c["start_us"]))
        if dialogue:
            before, after = neighboring_units(dialogue, c)
            for direction, unit in (("BEFORE", before), ("AFTER", after)):
                if unit:
                    lines.append(f"  OUTSIDE CUT ({direction}): {json.dumps(unit.text[:180], ensure_ascii=False)}\n")
            lines.append(f"  Timing precision: {dialogue.timing}\n")
    return "\n".join(lines)


def format_audio_evidence(evidence, duration_us):
    mix = evidence["mix"]
    level = {"unavailable": "unavailable", "silence": "measured silence"}.get(mix["state"])
    if mix["state"] == "measured":
        level = f"RMS {mix['rms']:.3g} of full scale"
    if 0 < mix["covered_us"] < duration_us:
        level += f" over {mix['covered_us'] / 1_000_000:.3f}s of the cut"
    if evidence["relative_db"] is not None:
        level += f" ({evidence['relative_db']:+.1f} dB vs. nearby audio)"
    pace = evidence["speech_pace"]
    if pace["timing"] == "unavailable":
        speech = "unavailable"
    else:
        method = "timed word onsets" if pace["timing"] == "word_onsets" else "segment estimate"
        speech = f"{pace['words_per_second']:.2f} words/s ({method})"
        if pace["covered_us"] < duration_us:
            speech += f" over {pace['covered_us'] / 1_000_000:.3f}s of transcript coverage"
    return f"  Mixed audio level: {level}. Speech pace: {speech}.\n"


def neighboring_units(dialogue, window):
    start, end = window["start_seg_idx"], window["end_seg_idx"]
    units = dialogue.units
    return units[start - 1] if start else None, units[end + 1] if end + 1 < len(units) else None


DIALOGUE_SELECTION_PROMPT = """Choose up to {max_choices} distinct clips from these dialogue candidates.
Each candidate gives a source interval and transcript excerpt. Choose a cut that preserves
the question or necessary setup, the answer, and any material qualification. Labeled
OUTSIDE CUT lines are surrounding context only. Use them to check that the cut makes
sense and preserves meaning. They will not be shown in the clip. Timing precision is
listed per candidate. Where two openings lead to the same answer, choose at most one.
Return an empty array if none works as a self-contained clip.

{candidates}

Copy the exact offered start and end times in seconds, including their decimal precision.
Return only a JSON array of objects with these fields:
{{"clip_number": 1, "start_time": 12.345678, "end_time": 47.345678,
  "title": "Short title", "hook": "Opening line", "why_viral": "Specific reason to watch",
  "viral_score": 7, "content_type": "story"}}
Scores range from 1 to 10. Content types: story, revelation, opinion, fact, humor, conflict, motivation.
"""

AUDIO_EVIDENCE_GUIDANCE = """Mixed audio levels and transcript pace are supporting observations.
Quiet speech can carry the moment. The mono mix may include speech, music, or crowd
noise. Identifying a sound or judging delivery requires listening to the clip."""


# ─────────────────────────────────────────────
# POST-PROCESSING: SNAP TO SENTENCE BOUNDARIES
# Safety net — guarantees no mid-sentence cuts
# ─────────────────────────────────────────────

def snap_to_boundaries(start: float, end: float, segments: list,
                        tolerance: float = 5.0) -> tuple:
    """
    Safety net: snaps timestamps to nearest sentence boundaries.
    Even if Gemini adjusts timestamps, this corrects them.
    Prefer snapping start EARLIER and end LATER
    so we never cut content short.
    """
    best_start = start
    best_end   = end

    # Snap start to nearest segment start (prefer going earlier)
    best_start_dist = tolerance
    for seg in segments:
        dist = start - seg["start"]  # Positive if seg starts before our start
        if 0 <= dist <= tolerance and dist < best_start_dist:
            best_start_dist = dist
            best_start      = seg["start"]

    # If nothing found going earlier, go later
    if best_start == start:
        for seg in segments:
            dist = abs(seg["start"] - start)
            if dist < best_start_dist:
                best_start_dist = dist
                best_start      = seg["start"]

    # Snap end to nearest segment end (prefer going later)
    best_end_dist = tolerance
    for seg in segments:
        dist = seg["end"] - end  # Positive if seg ends after our end
        if 0 <= dist <= tolerance and dist < best_end_dist:
            best_end_dist = dist
            best_end      = seg["end"]

    # If nothing found going later, go earlier
    if best_end == end:
        for seg in segments:
            dist = abs(seg["end"] - end)
            if dist < best_end_dist:
                best_end_dist = dist
                best_end      = seg["end"]

    return best_start, best_end


# ─────────────────────────────────────────────
# MAIN FUNCTION
# ─────────────────────────────────────────────

def find_viral_clips(segments: list, video_duration: int,
                     video_path: str = None, *, dialogue=None, options=None,
                     audio_evidence: DialogueAudioEvidence | None = None, audience=None) -> list:
    """Build, shortlist, and validate cuts using the captured evidence mode."""

    from app.core.observability import log_event
    if dialogue is not None:
        windows = create_dialogue_windows(dialogue, options)
        if not windows and audience is not None:
            windows = create_dialogue_windows(dialogue, options, min_words=1)
        if not windows:
            log_event("candidate_windows_found", item_count=0)
            return []

    # Older submissions use the captured audio scoring.
    audio_data = None
    if audio_evidence is None:
        log_event("audio_analysis_started")
        audio_data = analyze_audio(video_path, segments) if video_path and os.path.exists(video_path) else {}

    # Step 2: Create sentence-boundary windows
    log_event("candidate_windows_started")
    if dialogue is None:
        windows = create_sentence_boundary_windows(segments, min_duration=25, max_duration=88)
    log_event("candidate_windows_found", item_count=len(windows))

    if not windows:
        raise ValueError("No viable clip windows found. Video may be too short.")

    # Step 3: Score all windows
    log_event("candidate_scoring_started")
    scored = [score_window(w, segments if dialogue is None else [w], audio_data) for w in windows]

    # Sort by combined score
    scored.sort(key=lambda x: x["combined_score"], reverse=True)

    # Deduplicate — remove windows that overlap significantly with better ones
    deduplicated = []
    for window in scored:
        overlap = False
        for kept in deduplicated:
            # Check overlap
            overlap_start = max(window["start"], kept["start"])
            overlap_end   = min(window["end"],   kept["end"])
            if overlap_end > overlap_start:
                overlap_duration = overlap_end - overlap_start
                # If more than 50% overlap with a better-scoring window, skip
                if overlap_duration > window["duration"] * 0.5 and not (
                    dialogue is not None and openings_of_same_exchange(dialogue, window, kept)
                ):
                    overlap = True
                    break
        if not overlap:
            deduplicated.append(window)

    # Take top 15 diverse candidates for Gemini
    top_candidates = deduplicated[:15]
    if audio_evidence is not None:
        for candidate in top_candidates:
            interval = Interval(start_us=candidate["start_us"], end_us=candidate["end_us"])
            candidate["audio_evidence"] = audio_evidence.for_interval(interval)
    log_event("candidate_review_started", item_count=len(top_candidates))

    # Step 4: Gemini final selection
    candidates_text = format_candidates(top_candidates, dialogue, full_cuts=audience is not None)
    if dialogue is None:
        prompt = SELECTION_PROMPT.format(count=len(top_candidates), candidates=candidates_text)
        choice_options = {}
    else:
        prompt = DIALOGUE_SELECTION_PROMPT.format(max_choices=options.max_choices, candidates=candidates_text)
        if audience is not None:
            prompt = f"Rank the excerpts in order of suitability for this audience: {json.dumps(audience)}.\n{prompt}"
        if audio_evidence is not None:
            prompt = f"{AUDIO_EVIDENCE_GUIDANCE}\n\n{prompt}"
        choice_options = {"duration_bounds_us": (options.min_duration_us, options.max_duration_us),
                          "max_choices": options.max_choices}

    def generate(contents):
        return generate_text(contents, temperature=0.15, max_tokens=2000, json_output=True)
    by_bounds = {(c["start"], c["end"]): c for c in top_candidates}

    def validate(raw):
        choices = clip_choices(raw, top_candidates, video_duration, **choice_options)
        if dialogue is not None:
            chosen = [by_bounds[(choice["start_time"], choice["end_time"])] for choice in choices]
            if any(openings_of_same_exchange(dialogue, a, b) for i, a in enumerate(chosen) for b in chosen[i + 1:]):
                raise ValueError("Choose one opening for the same answer")
        return choices

    clips = validated_generate(generate, prompt=prompt, stage="selection", validate=validate)

    # Step 5: Validate + snap to sentence boundaries
    validated = []
    for clip in clips:
        start    = float(clip.get("start_time", 0))
        end      = float(clip.get("end_time",   0))

        # Safety snap to nearest sentence boundaries
        # Strict response validation already resolved the original candidate's
        # exact bounds. Editorial boundary improvements remain P07.

        duration = end - start
        if start < 0 or end <= start:
            continue
        if dialogue is None and (duration < 20 or duration > 95):
            continue
        if end > video_duration + 5:
            continue

        # clip_choices resolves the submitted times to this exact source interval.
        matching = by_bounds[(start, end)]
        evidence = {}
        if dialogue is not None:
            before, after = neighboring_units(dialogue, matching)
            evidence = {"start_us": matching["start_us"], "end_us": matching["end_us"],
                        "units": [unit.model_dump(mode="json") for unit in
                                  dialogue.units[matching["start_seg_idx"]:matching["end_seg_idx"] + 1]],
                        "context_before": before.model_dump(mode="json") if before else None,
                        "context_after": after.model_dump(mode="json") if after else None}
        if audio_evidence is not None:
            evidence["audio_evidence"] = matching["audio_evidence"]
        else:
            evidence["energy_score"] = matching["energy_score"]

        validated.append({
            "clip_number":    len(validated) + 1,
            "start_time":     start,
            "end_time":       end,
            "duration":       round(duration, 1),
            "title":          clip.get("title",        f"Clip {len(validated) + 1}"),
            "hook":           clip.get("hook",          ""),
            "why_viral":      clip.get("why_viral",     ""),
            "viral_score":    clip.get("viral_score",   7),
            "content_type":   clip.get("content_type",  "story"),
            "hook_score":     matching["hook_score"],
            "ending_score":   matching["ending_score"],
            "keyword_score":  matching["keyword_score"],
            "keywords_found": matching["keywords_found"],
            **evidence,
        })

    validated.sort(key=lambda x: x["viral_score"], reverse=True)
    log_event("candidate_review_completed", item_count=len(validated))

    return validated[:5]
# import os
# import json
# import re
# from google import genai
# # from dotenv import load_dotenv
# from audio_analyzer import (
#     analyze_audio,
#     score_window_energy,
#     score_window_speech_rate,
#     score_window_keywords,
#     pause_score_for_window,
# )

# load_dotenv()
# client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# # ─────────────────────────────────────────────
# # CANDIDATE WINDOW SCORING
# # ─────────────────────────────────────────────

# def score_all_windows(
#     segments:       list,
#     audio_data:     dict,
#     video_duration: int,
#     window_size:    int = 60,
#     step:           int = 15,
# ) -> list:
#     """
#     Slides a window across the video and scores every possible clip.
#     Combines 4 signals: audio energy, speech rate, keywords, pauses.
#     Returns top candidates sorted by combined score.
#     """
#     energy_timeline = audio_data.get("energy_timeline", [])
#     speech_windows  = audio_data.get("speech_windows",  [])
#     pauses          = audio_data.get("pauses",           [])
#     audio_available = audio_data.get("available",        False)

#     candidates = []

#     for start in range(0, max(1, int(video_duration) - window_size + 1), step):
#         end = min(start + window_size, video_duration)
#         if end - start < 25:
#             continue

#         # Get transcript text for this window
#         window_segments = [s for s in segments if s["start"] >= start and s["end"] <= end]
#         if not window_segments:
#             continue

#         window_text = " ".join(s["text"] for s in window_segments)
#         if len(window_text.split()) < 20:
#             continue

#         # ── Score each signal ──────────────────────────────────
#         energy_score  = score_window_energy(energy_timeline, start, end) * 10 if audio_available else 5.0
#         speech_score  = score_window_speech_rate(speech_windows, start, end) * 10 if audio_available else 5.0
#         keyword_score, matched_keywords = score_window_keywords(segments, start, end)
#         pause_bonus   = pause_score_for_window(pauses, start, end)

#         # ── Combined score (weighted) ──────────────────────────
#         # Keywords are most predictive, followed by energy, then speech rate, then pauses
#         combined = (
#             keyword_score * 0.40 +
#             energy_score  * 0.25 +
#             speech_score  * 0.20 +
#             pause_bonus   * 0.15
#         )

#         candidates.append({
#             "start":           start,
#             "end":             end,
#             "duration":        end - start,
#             "text":            window_text,
#             "combined_score":  round(combined, 3),
#             "energy_score":    round(energy_score, 2),
#             "speech_score":    round(speech_score, 2),
#             "keyword_score":   round(keyword_score, 2),
#             "pause_bonus":     round(pause_bonus, 2),
#             "keywords_found":  matched_keywords,
#         })

#     # Sort by combined score, return top 12 candidates for Gemini to pick from
#     candidates.sort(key=lambda x: x["combined_score"], reverse=True)
#     return candidates[:12]


# # ─────────────────────────────────────────────
# # GEMINI FINAL SELECTION PROMPT
# # ─────────────────────────────────────────────

# SELECTION_PROMPT = """You are a world-class viral content strategist who has helped channels grow from 0 to millions of subscribers.

# I have pre-analyzed a YouTube video and identified {count} high-potential clip candidates using audio energy, speech rate, keyword analysis, and pause detection. Each candidate already has a combined signal score.

# Your job: From these candidates, select the BEST 5 clips that will actually go viral on YouTube Shorts, Instagram Reels, and TikTok.

# WHAT MAKES A CLIP ACTUALLY GO VIRAL:
# 1. Hook in first 3 seconds — viewer must be unable to scroll past
# 2. Emotional trigger — surprise, anger, inspiration, curiosity, humor, or shock
# 3. Self-contained — makes complete sense without watching the full video  
# 4. Rewatchable — people watch it twice or share it
# 5. Comment-worthy — provokes strong reactions or opinions
# 6. Relatable OR aspirational — viewer sees themselves in it OR wants to be that
# 7. Quotable ending — last line people want to screenshot

# AVOID selecting clips that:
# - Start mid-sentence with no context
# - Are just technical explanations with no emotion
# - Require background knowledge to understand
# - End weakly or trail off

# CANDIDATES:
# {candidates}

# Respond ONLY with a valid JSON array. No explanation. No markdown. Raw JSON only.

# Format:
# [
#   {{
#     "clip_number": 1,
#     "start_time": 45.0,
#     "end_time": 98.0,
#     "title": "Punchy 6-word title",
#     "hook": "Exact opening line that stops the scroll",
#     "why_viral": "One specific sentence — what emotion does this trigger and why will people share it",
#     "viral_score": 9,
#     "content_type": "story|fact|opinion|revelation|humor|motivation"
#   }}
# ]

# viral_score: 1-10. Only include clips you genuinely believe score 6+.
# Select clips with diverse content_types when possible — variety keeps viewers watching more.
# """


# def format_candidates_for_prompt(candidates: list) -> str:
#     """Format top candidates into readable text for Gemini."""
#     lines = []
#     for i, c in enumerate(candidates, 1):
#         keywords_str = ", ".join(c["keywords_found"]) if c["keywords_found"] else "none"
#         lines.append(
#             f"CANDIDATE {i}:\n"
#             f"  Time: {c['start']:.0f}s - {c['end']:.0f}s ({c['duration']:.0f}s)\n"
#             f"  Combined Score: {c['combined_score']:.2f} | "
#             f"Energy: {c['energy_score']:.1f}/10 | "
#             f"Speech Rate: {c['speech_score']:.1f}/10 | "
#             f"Keywords: {c['keyword_score']:.1f}/10\n"
#             f"  Viral Keywords Found: {keywords_str}\n"
#             f"  Transcript: {c['text'][:300]}{'...' if len(c['text']) > 300 else ''}\n"
#         )
#     return "\n".join(lines)


# def find_viral_clips(segments: list, video_duration: int, video_path: str = None) -> list:
#     """
#     Main function — multi-signal viral clip detection.
    
#     Pipeline:
#     1. Analyze audio (energy, speech rate, pauses)
#     2. Score every possible clip window with combined signals
#     3. Send top candidates to Gemini for final intelligent selection
#     4. Return validated clips with rich metadata
#     """

#     # Step 1: Audio analysis
#     print("Running audio analysis...")
#     if video_path and os.path.exists(video_path):
#         audio_data = analyze_audio(video_path, segments)
#     else:
#         audio_data = {"energy_timeline": [], "speech_windows": [], "pauses": [], "available": False}

#     # Step 2: Score all windows
#     print("Scoring candidate windows...")
#     candidates = score_all_windows(segments, audio_data, video_duration)
#     print(f"Top {len(candidates)} candidates identified for Gemini review")

#     if not candidates:
#         raise ValueError("No viable clip candidates found in this video.")

#     # Step 3: Gemini final selection
#     candidates_text = format_candidates_for_prompt(candidates)
#     prompt = SELECTION_PROMPT.format(
#         count=len(candidates),
#         candidates=candidates_text,
#     )

#     import time
#     for attempt in range(3):
#         try:
#             response = client.models.generate_content(
#                 model="gemini-3.1-flash-lite-preview",
#                 contents=prompt,
#                 config=types.GenerateContentConfig(
#                     temperature=0.2,   # Low temperature = consistent, reliable picks
#                     max_output_tokens=2000,
#                 ),
#             )
#             break
#         except Exception as e:
#             if "503" in str(e) or "UNAVAILABLE" in str(e):
#                 if attempt < 2:
#                     print(f"Gemini overloaded, retrying in 5s...")
#                     time.sleep(5)
#                     continue
#             raise

#     raw = response.text.strip()
#     raw = re.sub(r"^```json\s*", "", raw)
#     raw = re.sub(r"\s*```$", "", raw)
#     raw = raw.strip()

#     clips = json.loads(raw)

#     # Step 4: Validate and enrich clips
#     validated = []
#     for clip in clips:
#         start    = float(clip.get("start_time", 0))
#         end      = float(clip.get("end_time", 0))
#         duration = end - start

#         if start < 0 or end <= start:
#             continue
#         if duration < 20 or duration > 120:
#             continue
#         if end > video_duration + 5:
#             continue

#         # Find matching candidate to get signal scores
#         matching = next(
#             (c for c in candidates if abs(c["start"] - start) < 10),
#             None
#         )

#         validated.append({
#             "clip_number":    clip.get("clip_number", len(validated) + 1),
#             "start_time":     start,
#             "end_time":       end,
#             "duration":       round(duration, 1),
#             "title":          clip.get("title", f"Clip {len(validated) + 1}"),
#             "hook":           clip.get("hook", ""),
#             "why_viral":      clip.get("why_viral", ""),
#             "viral_score":    clip.get("viral_score", 7),
#             "content_type":   clip.get("content_type", "story"),
#             "energy_score":   matching["energy_score"]  if matching else 5.0,
#             "keyword_score":  matching["keyword_score"] if matching else 5.0,
#             "keywords_found": matching["keywords_found"] if matching else [],
#         })

#     validated.sort(key=lambda x: x["viral_score"], reverse=True)
#     print(f"Final: {len(validated)} viral clips selected")
#     return validated[:5]
# import os
# import json
# import re
# from google import genai
# # from dotenv import load_dotenv

# load_dotenv()

# client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# VIRAL_PROMPT = """You are an expert viral content analyst for YouTube Shorts, Instagram Reels, and TikTok.

# You will receive a transcript of a YouTube video with timestamps. Your job is to identify the TOP 5 most viral-worthy clips.

# A viral clip has ONE OR MORE of these qualities:
# - A strong HOOK in the first 3 seconds (surprising, bold, or controversial statement)
# - A shocking or counterintuitive fact
# - A strong opinion or hot take
# - An emotional or funny moment
# - A clear beginning, middle, and end (a mini story)
# - Something people would screenshot or share
# - A quotable, memorable line

# RULES:
# - Each clip must be between 30 seconds and 90 seconds long
# - Clips should NOT overlap each other
# - Pick the BEST moments, not just the first ones
# - Each clip must make sense on its own without watching the full video

# Transcript:
# {transcript}

# Respond ONLY with a valid JSON array. No explanation, no markdown, no backticks. Just raw JSON.

# Format:
# [
#   {{
#     "clip_number": 1,
#     "start_time": 45.2,
#     "end_time": 98.7,
#     "title": "Short punchy title for this clip (max 8 words)",
#     "hook": "The opening line that makes this viral",
#     "why_viral": "One sentence explaining why this will perform well",
#     "viral_score": 8
#   }}
# ]

# viral_score is from 1-10. Only include clips scoring 6 or above.
# """


# def find_viral_clips(segments: list, video_duration: int) -> list:
#     transcript_lines = []
#     for seg in segments:
#         timestamp = f"[{seg['start']:.1f}s]"
#         transcript_lines.append(f"{timestamp} {seg['text']}")
#     transcript = "\n".join(transcript_lines)

#     if len(transcript) > 50000:
#         transcript = transcript[:50000] + "\n... (transcript truncated)"

#     prompt = VIRAL_PROMPT.format(transcript=transcript)

#     response = client.models.generate_content(
#         model="gemini-3.1-flash-lite-preview",
#         contents=prompt,
#         config=types.GenerateContentConfig(
#             temperature=0.3,
#             max_output_tokens=2000,
#         ),
#     )

#     raw = response.text.strip()
#     raw = re.sub(r"^```json\s*", "", raw)
#     raw = re.sub(r"\s*```$", "", raw)
#     raw = raw.strip()

#     clips = json.loads(raw)

#     validated = []
#     for clip in clips:
#         start = float(clip.get("start_time", 0))
#         end = float(clip.get("end_time", 0))
#         duration = end - start

#         if start < 0 or end <= start:
#             continue
#         if duration < 20 or duration > 120:
#             continue
#         if end > video_duration + 5:
#             continue

#         validated.append({
#             "clip_number": clip.get("clip_number", len(validated) + 1),
#             "start_time": start,
#             "end_time": end,
#             "duration": round(duration, 1),
#             "title": clip.get("title", f"Clip {len(validated) + 1}"),
#             "hook": clip.get("hook", ""),
#             "why_viral": clip.get("why_viral", ""),
#             "viral_score": clip.get("viral_score", 7),
#         })

#     validated.sort(key=lambda x: x["viral_score"], reverse=True)
#     return validated[:5]
# import os
# import json
# import re
# import google.generativeai as genai
# from dotenv import load_dotenv

# load_dotenv()

# genai.configure(api_key=os.getenv("GEMINI_API_KEY"))


# VIRAL_PROMPT = """You are an expert viral content analyst for YouTube Shorts, Instagram Reels, and TikTok.

# You will receive a transcript of a YouTube video with timestamps. Your job is to identify the TOP 5 most viral-worthy clips.

# A viral clip has ONE OR MORE of these qualities:
# - A strong HOOK in the first 3 seconds (surprising, bold, or controversial statement)
# - A shocking or counterintuitive fact
# - A strong opinion or hot take
# - An emotional or funny moment
# - A clear beginning, middle, and end (a mini story)
# - Something people would screenshot or share
# - A quotable, memorable line

# RULES:
# - Each clip must be between 30 seconds and 90 seconds long
# - Clips should NOT overlap each other
# - Pick the BEST moments, not just the first ones
# - Each clip must make sense on its own without watching the full video

# Transcript:
# {transcript}

# Respond ONLY with a valid JSON array. No explanation, no markdown, no backticks. Just raw JSON.

# Format:
# [
#   {{
#     "clip_number": 1,
#     "start_time": 45.2,
#     "end_time": 98.7,
#     "title": "Short punchy title for this clip (max 8 words)",
#     "hook": "The opening line that makes this viral",
#     "why_viral": "One sentence explaining why this will perform well",
#     "viral_score": 8
#   }}
# ]

# viral_score is from 1-10. Only include clips scoring 6 or above.
# """


# def find_viral_clips(segments: list, video_duration: int) -> list:
#     transcript_lines = []
#     for seg in segments:
#         timestamp = f"[{seg['start']:.1f}s]"
#         transcript_lines.append(f"{timestamp} {seg['text']}")
#     transcript = "\n".join(transcript_lines)

#     if len(transcript) > 50000:
#         transcript = transcript[:50000] + "\n... (transcript truncated)"

#     model = genai.GenerativeModel("gemini-1.5-flash")

#     prompt = VIRAL_PROMPT.format(transcript=transcript)

#     response = model.generate_content(
#         prompt,
#         generation_config=genai.types.GenerationConfig(
#             temperature=0.3,
#             max_output_tokens=2000,
#         ),
#     )

#     raw = response.text.strip()
#     raw = re.sub(r"^```json\s*", "", raw)
#     raw = re.sub(r"\s*```$", "", raw)
#     raw = raw.strip()

#     clips = json.loads(raw)

#     validated = []
#     for clip in clips:
#         start = float(clip.get("start_time", 0))
#         end = float(clip.get("end_time", 0))
#         duration = end - start

#         if start < 0 or end <= start:
#             continue
#         if duration < 20 or duration > 120:
#             continue
#         if end > video_duration + 5:
#             continue

#         validated.append({
#             "clip_number": clip.get("clip_number", len(validated) + 1),
#             "start_time": start,
#             "end_time": end,
#             "duration": round(duration, 1),
#             "title": clip.get("title", f"Clip {len(validated) + 1}"),
#             "hook": clip.get("hook", ""),
#             "why_viral": clip.get("why_viral", ""),
#             "viral_score": clip.get("viral_score", 7),
#         })

#     validated.sort(key=lambda x: x["viral_score"], reverse=True)
#     return validated[:5]

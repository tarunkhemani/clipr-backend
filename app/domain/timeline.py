from typing import Literal

from pydantic import Field, model_validator

from app.domain.base import ClientId, Contract, Digest, Id, PositiveInt, Rational, Text, TimeUs, UnitFloat, Versioned, unique


class Interval(Contract):
    start_us: TimeUs
    end_us: TimeUs

    @model_validator(mode="after")
    def ordered(self):
        if self.end_us <= self.start_us:
            raise ValueError("Intervals must have positive duration")
        return self


class Word(Contract):
    id: Id
    text: Text
    source: Interval | None = None
    confidence: UnitFloat | None = None
    speaker_id: str | None = None


class Transcript(Versioned):
    id: Id
    asset_id: Id
    language: str = Field(default="en", min_length=2, max_length=35)
    timing_granularity: Literal["word", "segment", "none"]
    text: str
    words: list[Word] = Field(default_factory=list)
    segments: list[Interval] = Field(default_factory=list)
    segment_texts: list[str] = Field(default_factory=list)
    raw_asr_asset_id: Id | None = None

    @model_validator(mode="after")
    def timing(self):
        unique((w.id for w in self.words), "word IDs")
        if self.segment_texts and (len(self.segment_texts) != len(self.segments) or any(not s.strip() for s in self.segment_texts)):
            raise ValueError("Segment text must describe every timed segment")
        if self.timing_granularity == "word" and any(w.source is None for w in self.words):
            raise ValueError("Word timing requires a source interval for every occurrence")
        if self.timing_granularity != "word" and any(w.source is not None for w in self.words):
            raise ValueError("Segment/unknown timing must not masquerade as word timing")
        if self.timing_granularity == "segment" and not self.segments:
            raise ValueError("Segment timing requires segments")
        if self.timing_granularity == "none" and self.segments:
            raise ValueError("Untimed transcripts cannot contain timed segments")
        for intervals in ([w.source for w in self.words if w.source], self.segments):
            if any(b.start_us < a.start_us for a, b in zip(intervals, intervals[1:])):
                raise ValueError("Transcript occurrences must follow source order")
        return self


class ScriptWord(Contract):
    id: Id
    text: Text


class CropKeyframe(Contract):
    """Rectangle in the displayed image after rotation and pixel-aspect correction."""

    time_us: TimeUs = Field(description="Time relative to the sequence item, in microseconds")
    x: UnitFloat
    y: UnitFloat
    width: UnitFloat
    height: UnitFloat

    @model_validator(mode="after")
    def bounds(self):
        if self.width <= 0 or self.height <= 0 or self.x + self.width > 1 or self.y + self.height > 1:
            raise ValueError("Crop must lie within normalized image bounds")
        return self


class ProtectedArea(Contract):
    """A normalized rectangle in the upright image or output canvas."""
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def bounds(self):
        if self.x + self.width > 1 or self.y + self.height > 1:
            raise ValueError("Protected area must fit inside the canvas")
        return self


class FramingPanel(Contract):
    """Fixed source crop and canvas destination sharing the item's source clock."""
    crop: ProtectedArea
    destination: ProtectedArea


class FramingRegion(Contract):
    """Required upright source rectangle, timed relative to one sequence item."""
    timeline: Interval
    box: ProtectedArea
    role: Literal["face", "screen_result", "region"] = "region"
    origin: Literal["automatic", "creator"] = "creator"
    subject_id: str | None = Field(default=None, min_length=1, max_length=128)


class FramingOverride(Contract):
    mode: Literal["fit", "fill", "manual", "both", "subject", "region"]
    crop: list[CropKeyframe] = Field(default_factory=list, max_length=64)
    regions: list[FramingRegion] = Field(default_factory=list, max_length=32)
    subject_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def intent(self):
        if (self.mode == "manual") != bool(self.crop):
            raise ValueError("Manual framing requires crop keys; other modes resolve their own crop")
        if (self.mode == "subject") != bool(self.subject_id):
            raise ValueError("Subject locking requires one captured subject")
        if self.mode == "region" and not self.regions:
            raise ValueError("Region framing requires a timed creator mark")
        if any(region.origin != "creator" for region in self.regions):
            raise ValueError("Overrides accept creator marks, not replacement observations")
        return self


class FramingSaveReceipt(Contract):
    save_id: Id
    client_id: ClientId
    request_hash: Digest
    revision: PositiveInt


class CapturedClip(Contract):
    """Immutable output identity; edits belong to its sequence and revision."""
    job_id: Id
    job_revision: PositiveInt
    output_asset_id: Id
    recipe_asset_id: Id
    recipe_hash: Digest
    original_sequence_hash: Digest | None = Field(default=None, exclude_if=lambda value: value is None)
    cut_id: Id
    source_asset_id: Id
    source: Interval
    receipts: list[FramingSaveReceipt] = Field(default_factory=list, max_length=64)


class ReviewedCut(Contract):
    job_id: Id
    analysis_id: Id | None
    source_asset_id: Id
    source: Interval
    captions_enabled: bool

    @model_validator(mode="after")
    def caption_source(self):
        if self.captions_enabled and self.analysis_id is None:
            raise ValueError("Speech captions require an analysis of the original source")
        return self


class Scene(Contract):
    id: Id
    script_word_ids: list[Id] = Field(min_length=1)
    timeline: Interval
    visual_brief: str = ""
    asset_choices: list[Id] = Field(default_factory=list)
    selected_asset_id: Id | None = None
    intentional_black: bool = False
    review_state: Literal["needs_review", "approved", "failed"] = "needs_review"

    @model_validator(mode="after")
    def selection(self):
        unique(self.asset_choices, "scene asset choices")
        if self.selected_asset_id and self.selected_asset_id not in self.asset_choices:
            raise ValueError("Selected scene asset must be one of its choices")
        if self.intentional_black and self.selected_asset_id:
            raise ValueError("Black scene cannot also select an asset")
        if self.review_state == "approved" and not (self.selected_asset_id or self.intentional_black):
            raise ValueError("Approved scene needs an asset or intentional black")
        return self


class SequenceItem(Contract):
    id: Id
    asset_id: Id | None = None
    scene_id: Id | None = None
    source: Interval | None = None
    timeline: Interval
    intentional_black: bool = False
    transition_in_us: TimeUs = 0
    framing: Literal["fit", "fill", "manual", "panels"] | None = Field(default=None,
        description="Per-item layout. Omitted layouts use the renderer default; saved crops use manual framing.")
    crop: list[CropKeyframe] = Field(default_factory=list)
    panels: list[FramingPanel] = Field(default_factory=list, max_length=2, exclude_if=lambda panels: not panels)
    framing_review: str | None = Field(default=None, min_length=1, max_length=500, exclude_if=lambda reason: reason is None)
    protected_regions: list[FramingRegion] = Field(default_factory=list, max_length=256, exclude_if=lambda regions: not regions)
    framing_override: FramingOverride | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def mapping(self):
        if self.intentional_black:
            if self.asset_id or self.source:
                raise ValueError("Intentional black has no source")
        elif not self.asset_id:
            raise ValueError("Sequence item requires an asset or intentional black")
        if self.framing == "manual" and not self.crop:
            raise ValueError("Manual framing requires a crop rectangle")
        if self.crop and (self.intentional_black or self.framing in {"fit", "fill", "panels"}):
            raise ValueError("Saved crops require a source and manual framing")
        if self.framing == "panels":
            if self.intentional_black or not self.source or len(self.panels) != 2:
                raise ValueError("Synchronized framing requires two panels and one source interval")
            left, right = (panel.destination for panel in self.panels)
            if (left.x < right.x + right.width and right.x < left.x + left.width
                    and left.y < right.y + right.height and right.y < left.y + left.height):
                raise ValueError("Synchronized panels must not overlap on the canvas")
        elif self.panels:
            raise ValueError("Saved panels require synchronized framing")
        if self.source and self.source.end_us - self.source.start_us != self.timeline.end_us - self.timeline.start_us:
            raise ValueError("Schema v1 maps source to sequence time at 1:1 speed")
        unique((k.time_us for k in self.crop), "crop keyframe times")
        if self.crop != sorted(self.crop, key=lambda k: k.time_us):
            raise ValueError("Crop keyframes must be ordered")
        if any(k.time_us >= self.timeline.end_us - self.timeline.start_us for k in self.crop):
            raise ValueError("Crop keyframe lies outside item")
        duration = self.timeline.end_us - self.timeline.start_us
        if self.protected_regions and (self.intentional_black or not self.source):
            raise ValueError("Timed framing regions require a source interval")
        if any(region.timeline.end_us > duration for region in self.protected_regions):
            raise ValueError("Protected region lies outside its item")
        if self.framing_override:
            keys = self.framing_override.crop
            if keys != sorted(keys, key=lambda key: key.time_us) or len({key.time_us for key in keys}) != len(keys):
                raise ValueError("Override crop keys must be distinct and ordered")
            if any(key.time_us >= duration for key in keys) or any(region.timeline.end_us > duration for region in self.framing_override.regions):
                raise ValueError("Framing override lies outside its captured item")
        return self

    def source_to_sequence_us(self, source_us: int) -> int:
        if type(source_us) is not int or not self.source or not self.source.start_us <= source_us <= self.source.end_us:
            raise ValueError("Source time is outside item")
        return self.timeline.start_us + source_us - self.source.start_us

    def sequence_to_source_us(self, sequence_us: int) -> int:
        if type(sequence_us) is not int or not self.source or not self.timeline.start_us <= sequence_us <= self.timeline.end_us:
            raise ValueError("Sequence time is outside item")
        return self.source.start_us + sequence_us - self.timeline.start_us


class CaptionCue(Contract):
    id: Id
    text: Text
    timeline: Interval
    word_ids: list[Id] = Field(default_factory=list)


CaptionLook = Literal["classic", "big-yellow"]
CLASSIC_LOOK, BIG_LOOK = "classic", "big-yellow"


class CaptionStyle(Contract):
    # Left out of saved data for the classic look, so earlier projects keep their exact bytes and hashes.
    # The big-yellow look draws with Anton whatever `font` says.
    look: CaptionLook = Field(default=CLASSIC_LOOK, exclude_if=lambda look: look == CLASSIC_LOOK)
    font: Literal["BebasNeue"] = "BebasNeue"
    size: int = Field(default=72, strict=True, ge=1, le=300)
    color: str = Field(default="#FFFFFF", pattern=r"^#[0-9A-Fa-f]{6}$")
    highlight_color: str = Field(default="#FFE600", pattern=r"^#[0-9A-Fa-f]{6}$")
    position: Literal["top", "center", "bottom"] = "bottom"
    words_per_cue: int = Field(default=4, strict=True, ge=1, le=30)
    chars_per_line: int = Field(default=28, strict=True, ge=8, le=100)
    max_lines: int = Field(default=2, strict=True, ge=1, le=4)
    pause_break_us: TimeUs = 400_000
    # Pixel values scale from a 1080-wide canvas; margins include the background.
    margin_x: int = Field(default=64, strict=True, ge=0, le=500)
    margin_top: int = Field(default=120, strict=True, ge=0, le=1000)
    margin_bottom: int = Field(default=180, strict=True, ge=0, le=1000)
    stroke_width: int = Field(default=3, strict=True, ge=0, le=20)
    stroke_color: str = Field(default="#000000", pattern=r"^#[0-9A-Fa-f]{6}$")
    background_color: str = Field(default="#000000", pattern=r"^#[0-9A-Fa-f]{6}$")
    background_opacity: UnitFloat = 0.65
    padding: int = Field(default=18, strict=True, ge=0, le=100)


def caption_style_for(look: CaptionLook) -> CaptionStyle:
    """The starting style of a look. The big margins keep text off the areas Instagram and YouTube cover."""
    if look == CLASSIC_LOOK:
        return CaptionStyle()
    return CaptionStyle(look=BIG_LOOK, size=124, stroke_width=11, chars_per_line=16, margin_x=192, margin_top=288,
                        margin_bottom=672, background_opacity=0, padding=0)


class AudioItem(Contract):
    id: Id
    asset_id: Id
    source: Interval
    timeline: Interval
    role: Literal["narration", "music", "original"]
    gain: float = Field(default=1, ge=0, le=4)

    @model_validator(mode="after")
    def timing(self):
        if self.source.end_us - self.source.start_us != self.timeline.end_us - self.timeline.start_us:
            raise ValueError("Audio source and timeline durations must match")
        return self


class Sequence(Versioned):
    id: Id
    arcade_loop: str | None = Field(default=None, pattern=r"^(tidal-run-v1|youtube-ZUtPoZeoQ1Y-v1|youtube-74voi0vlxHE-v1|youtube-i0M4ARe9v0Y-v1):[a-f0-9]{64}$",
                                    exclude_if=lambda value: value is None)
    width: PositiveInt = 1080
    height: PositiveInt = 1920
    frame_rate: Rational = Field(default_factory=lambda: Rational(numerator=30, denominator=1))
    duration_us: TimeUs
    items: list[SequenceItem] = Field(min_length=1)
    captions: list[CaptionCue] = Field(default_factory=list)
    caption_style: CaptionStyle = Field(default_factory=CaptionStyle)
    protected_areas: list[ProtectedArea] = Field(default_factory=list, max_length=32)
    captions_required: bool = False
    narration_required: bool = False
    audio: list[AudioItem] = Field(default_factory=list)
    captured_clip: CapturedClip | None = Field(default=None, exclude_if=lambda value: value is None)
    reviewed_cut: ReviewedCut | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def coverage(self):
        unique((x.id for x in [*self.items, *self.captions, *self.audio]), "sequence IDs")
        previous_end = 0
        for index, item in enumerate(self.items):
            overlap = previous_end - item.timeline.start_us
            if overlap != item.transition_in_us or (index == 0 and overlap != 0):
                raise ValueError("Timeline gaps/overlaps require explicit black items/transitions")
            if item.timeline.end_us <= previous_end or item.transition_in_us >= item.timeline.end_us - item.timeline.start_us:
                raise ValueError("Transition must leave visible time in each item")
            if index and overlap >= self.items[index - 1].timeline.end_us - self.items[index - 1].timeline.start_us:
                raise ValueError("Transition exceeds preceding item")
            previous_end = item.timeline.end_us
        if previous_end != self.duration_us:
            raise ValueError("Items must cover exactly the sequence duration")
        capture, review = self.captured_clip, self.reviewed_cut
        if capture and review and (capture.job_id, capture.source_asset_id) != (review.job_id, review.source_asset_id):
            raise ValueError("A reviewed cut must use its captured job and source")
        cut = review or capture
        if cut:
            if cut.source.end_us - cut.source.start_us != self.duration_us or any(
                    item.asset_id != cut.source_asset_id or item.source is None or item.scene_id
                    or item.transition_in_us or item.source.start_us != cut.source.start_us + item.timeline.start_us
                    or item.source.end_us != cut.source.start_us + item.timeline.end_us for item in self.items):
                raise ValueError("A clip sequence must cover its saved interval on the original source clock")
        if review and self.audio and (len(self.audio) != 1 or self.audio[0].asset_id != review.source_asset_id
                or self.audio[0].role != "original" or self.audio[0].source != review.source
                or self.audio[0].timeline != Interval(start_us=0, end_us=self.duration_us)):
            raise ValueError("A reviewed cut uses the original audio on the same source interval")
        if review and not review.captions_enabled and self.captions_required:
            raise ValueError("A cut with captions disabled cannot require burned captions")
        for track in (self.captions, self.audio):
            if any(x.timeline.end_us > self.duration_us for x in track):
                raise ValueError("Track interval lies outside sequence")
        if any(b.timeline.start_us < a.timeline.end_us for a, b in zip(self.captions, self.captions[1:])):
            raise ValueError("Caption cues must be ordered and non-overlapping")
        if self.captions_required and not self.captions:
            raise ValueError("Required captions are missing")
        if self.narration_required:
            end = 0
            for audio in sorted((a for a in self.audio if a.role == "narration"), key=lambda a: a.timeline.start_us):
                if audio.timeline.start_us != end:
                    raise ValueError("Required narration must cover the sequence without gaps/overlap")
                end = audio.timeline.end_us
            if end != self.duration_us:
                raise ValueError("Required narration does not cover sequence")
        return self


class ProjectSettings(Contract):
    selection_prompt: str = ""
    selection_model: str = "default"
    voice: str = "guy"
    voice_rate: float = Field(default=1, ge=0.5, le=2)


class ClipReviewDecision(Contract):
    job_id: Id
    source_asset_id: Id
    analysis_id: Id | None
    output_asset_id: Id | None = None
    cut_id: Id | None = None
    source: Interval
    choice: Literal["kept", "skipped", "manual"]

    @model_validator(mode="after")
    def output_identity(self):
        if self.choice == "manual" and (self.output_asset_id is not None or self.cut_id is not None):
            raise ValueError("A manual interval has no suggested output")
        if self.choice != "manual" and (self.output_asset_id is None or self.cut_id is None or self.analysis_id is None):
            raise ValueError("A reviewed output requires the asset, cut and analysis IDs")
        return self


class EditSnapshot(Versioned):
    asset_ids: list[Id] = Field(default_factory=list)
    transcripts: list[Transcript] = Field(default_factory=list)
    script: list[ScriptWord] = Field(default_factory=list)
    scenes: list[Scene] = Field(default_factory=list)
    sequences: list[Sequence] = Field(default_factory=list)
    settings: ProjectSettings = Field(default_factory=ProjectSettings)
    clip_reviews: list[ClipReviewDecision] = Field(default_factory=list, exclude_if=lambda reviews: not reviews)

    @model_validator(mode="after")
    def references(self):
        unique(self.asset_ids, "asset references")
        unique(((review.job_id, review.output_asset_id) for review in self.clip_reviews), "clip reviews")
        ids = [x.id for x in [*self.transcripts, *self.script, *self.scenes, *self.sequences]]
        ids += [w.id for t in self.transcripts for w in t.words]
        ids += [x.id for s in self.sequences for x in [*s.items, *s.captions, *s.audio]]
        unique(ids, "internal IDs")
        assets, words = set(self.asset_ids), {w.id for t in self.transcripts for w in t.words}
        script_positions = {w.id: i for i, w in enumerate(self.script)}
        scenes = {s.id: s for s in self.scenes}
        references = {t.asset_id for t in self.transcripts} | {t.raw_asr_asset_id for t in self.transcripts if t.raw_asr_asset_id}
        references.update(review.source_asset_id for review in self.clip_reviews)
        references.update(review.output_asset_id for review in self.clip_reviews if review.output_asset_id is not None)
        for scene in self.scenes:
            positions = [script_positions.get(w, -1) for w in scene.script_word_ids]
            if positions[0] < 0 or positions != list(range(positions[0], positions[0] + len(positions))):
                raise ValueError("Scene must reference a contiguous canonical script word span")
            references.update(scene.asset_choices)
        for sequence in self.sequences:
            if sequence.captured_clip:
                references.update((sequence.captured_clip.output_asset_id, sequence.captured_clip.recipe_asset_id,
                                   sequence.captured_clip.source_asset_id))
            for item in sequence.items:
                if item.asset_id:
                    references.add(item.asset_id)
                if item.scene_id:
                    scene = scenes.get(item.scene_id)
                    if not scene or scene.timeline != item.timeline or scene.selected_asset_id != item.asset_id or scene.intentional_black != item.intentional_black:
                        raise ValueError("Scene item must match its scene timing and selected visual")
            references.update(a.asset_id for a in sequence.audio)
            for cue in sequence.captions:
                unique(cue.word_ids, "caption word references")
                if not set(cue.word_ids) <= words:
                    raise ValueError("Caption references missing transcript occurrences")
        if not references <= assets:
            raise ValueError("Snapshot contains missing asset references")
        return self

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from app.core.settings import get_settings, initialize_storage
from app.domain.captions import ProtectedArea
from app.domain.timeline import CaptionStyle
from app.media.ass_captions import burn_captions, export_sidecar, layout_group, render_ass, render_srt
from app.media.captions import seconds_us, track_from_entries
from app.media.errors import MediaError
from app.media.probe import probe_media
from app.media.render import render_media


def word(i, text, start, end):
    return {"id": f"{i:032x}", "word": text, "start_us": start, "end_us": end}


@pytest.mark.parametrize("size", [0, 50_000, True, 72.5])
def test_font_size_budget_is_enforced_by_the_persisted_contract(size):
    with pytest.raises(ValidationError):
        CaptionStyle(size=size)


def test_grouping_retains_occurrences_pauses_and_punctuation():
    from caption_builder import build_caption_chunks, track_from_chunks
    entries = [word(1, "Go,", 110_003, 230_017), word(2, "go!", 380_049, 710_003),
               word(3, "Wait", 730_000, 900_000), word(4, "again", 1_600_000, 1_730_000)]
    chunks = build_caption_chunks(entries)
    track = track_from_chunks(chunks, 2_000_000)
    assert [g.text for g in track.groups] == ["Go, go!", "Wait", "again"]
    assert [(w.id, w.timeline.start_us, w.timeline.end_us) for g in track.groups for w in g.words] == [
        (e["id"], e["start_us"], e["end_us"]) for e in entries]
    assert track.groups[-1].timeline.end_us == 1_730_000  # No minimum-duration extension.


def test_clip_mapping_keeps_ids_and_clips_only_at_edit_boundaries():
    track = track_from_entries([word(1, "first", 90, 210), word(2, "last", 290, 510)], 200, source_start_us=200)
    assert [(w.id, w.timeline.start_us, w.timeline.end_us) for g in track.groups for w in g.words] == [
        (f"{1:032x}", 0, 10), (f"{2:032x}", 90, 200)]


def test_the_occurrence_limit_counts_the_clip_not_the_whole_recording():
    entries = [word(i, "word", i * 100_000, (i + 1) * 100_000) for i in range(20_001)]
    track = track_from_entries(entries, 1_000_000, source_start_us=1_999_000_000)
    assert [w.id for g in track.groups for w in g.words] == [e["id"] for e in entries[19_990:20_000]]
    with pytest.raises(MediaError) as caught:
        track_from_entries(entries, 2_000_100_000)
    assert caught.value.code == "caption_track_too_large"


def test_coarse_phrases_never_become_invented_words():
    track = track_from_entries([{"text": "Go, go! Dr. Singh paid $42.", "start": .2, "end": 2.9}], 3_000_000)
    assert len(track.groups) == 1 and not track.groups[0].words
    ass = render_ass(track, 1080, 1920)
    assert "00E6FF" not in ass and len([s for s in ass.splitlines() if s.startswith("Dialogue: 1")]) == 1
    assert "00:00:00,200 --> 00:00:02,900" in render_srt(track)


@pytest.mark.parametrize("entries", [
    [word(1, "a", 200, 100)], [word(1, "a", 100, 200), word(1, "a", 300, 400)],
    [word(1, "a", 300, 400), word(2, "b", 100, 200)], [word(1, "two words", 0, 100)],
    [{"text": "a", "start": float("nan"), "end": 1}], [{"text": "a", "start": 0, "end": float("inf")}],
    [{"text": "a", "start": 0, "end": 1}, {"text": "b", "start": .5, "end": 1.2}],
    [{"text": None, "start": 0, "end": 1}],
    [{"text": "a", "start": 0, "end": 1, "timing_granularity": "unknown"}],
])
def test_invalid_caption_inputs_are_rejected(entries):
    with pytest.raises(MediaError):
        track_from_entries(entries, 2_000_000)


def test_ass_rounding_uses_absolute_boundaries_and_silence_has_no_highlight():
    track = track_from_entries([word(1, "Go,", 110_003, 230_017), word(2, "go!", 380_049, 710_003)], 1_000_000)
    events = [l for l in render_ass(track, 1080, 1920).splitlines() if l.startswith("Dialogue: 1")]
    assert "0:00:00.12,0:00:00.24" in events[0]
    assert "0:00:00.24,0:00:00.39" in events[1] and "00E6FF" not in events[1]
    assert "0:00:00.39,0:00:00.72" in events[2]
    assert events[0].count("00E6FF") == events[2].count("00E6FF") == 1
    assert seconds_us("1.000001") == 1_000_001


@pytest.mark.parametrize("position", ["top", "center", "bottom"])
def test_layout_controls_and_protected_area(position):
    track = track_from_entries([{"text": "A useful caption with two lines", "start": 0, "end": 1}], 1_000_000,
        style=CaptionStyle(position=position, chars_per_line=18),
        protected_areas=[ProtectedArea(x=0, y=.75, width=1, height=.25)])
    layout = layout_group(track.groups[0], track, 1080, 1920)
    assert len(layout.lines) == 2
    assert layout.y >= 120 and layout.y + layout.height <= 1440
    assert layout.x >= 64 and layout.x + layout.width <= 1016


def test_protected_space_mixed_script_font_and_missing_glyphs():
    track = track_from_entries([{"text": "Caption", "start": 0, "end": 1}], 1_000_000,
        protected_areas=[ProtectedArea(x=0, y=0, width=1, height=1)])
    with pytest.raises(MediaError, match="protected"):
        render_ass(track, 1080, 1920)
    mixed = track_from_entries([{"text": "एक हिन्दी caption", "start": 0, "end": 1}], 1_000_000)
    ass = render_ass(mixed, 1080, 1920)
    assert r"\fnNoto Sans Devanagari" in ass and "हिन्दी" in ass and "caption" in ass
    unsupported = track_from_entries([{"text": "龍", "start": 0, "end": 1}], 1_000_000)
    with pytest.raises(MediaError) as error:
        render_ass(unsupported, 1080, 1920)
    assert error.value.code == "caption_glyph_unavailable"


def test_automatic_clip_fits_a_long_measured_phrase_without_changing_its_timing():
    from app.media.captions import fit_clip_phrases
    phrase = "A longer measured phrase with several details that all belong to the same transcript segment. " * 2
    track = track_from_entries([{"text": phrase.strip(), "start": 1, "end": 9}], 10_000_000)
    with pytest.raises(MediaError, match="more lines"):
        render_ass(track, 1080, 1920)
    fitted = fit_clip_phrases(track)
    assert fitted.groups == track.groups and not fitted.groups[0].words
    assert len(layout_group(fitted.groups[0], fitted, 1080, 1920).lines) <= fitted.style.max_lines
    assert "0:00:01.00,0:00:09.00" in render_ass(fitted, 1080, 1920)


def test_fit_matte_keeps_short_and_long_cues_below_the_picture():
    from app.media.captions import captions_below_picture, fit_clip_phrases
    track = track_from_entries([{"start": 0, "end": 1, "text": "Let's go."},
        {"start": 1, "end": 5, "text": "A longer measured phrase keeps its source timing and wraps onto a second line."}],
        5_000_000)
    fitted = captions_below_picture(track, 1080, 1920, 1264)
    assert fitted.groups == track.groups and fitted.style.size > track.style.size
    layouts = [layout_group(group, fitted, 1080, 1920) for group in fitted.groups]
    assert all(1264 <= layout.y < 1490 and layout.y + layout.height <= 1740 for layout in layouts)
    assert 1264 < min(layout.y for layout in layouts) <= 1274
    assert captions_below_picture(track, 1080, 1920, 1920) == fit_clip_phrases(track)


def test_overlapping_words_keep_their_individual_intervals():
    track = track_from_entries([word(1, "Go,", 0, 500_000), word(2, "go!", 300_000, 700_000)], 1_000_000,
        style=CaptionStyle(words_per_cue=1))
    assert len(track.groups) == 1
    events = [s for s in render_ass(track, 1080, 1920).splitlines() if s.startswith("Dialogue: 1")]
    assert "0:00:00.30,0:00:00.50" in events[1] and events[1].count("00E6FF") == 2


def test_sub_centisecond_words_are_not_silently_omitted():
    track = track_from_entries([word(1, "Go", 100_001, 100_002)], 1_000_000)
    with pytest.raises(MediaError) as error:
        render_ass(track, 1080, 1920)
    assert error.value.code == "caption_timing_too_short"


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    # Filtergraph punctuation and apostrophes must survive both escaping levels.
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "creator's [clip],; data"))
    get_settings.cache_clear()
    settings = get_settings()
    initialize_storage(settings)
    yield settings
    get_settings.cache_clear()


def test_sidecars_publish_safely_and_keep_long_absolute_timing(environment):
    track = track_from_entries([word(1, "Élodie", 3_661_234_001, 3_661_499_999)], 3_662_000_000)
    folder = environment.directory("clips")
    ass, srt = folder / "captions.ass", folder / "captions.srt"
    export_sidecar(track, str(ass))
    export_sidecar(track, str(srt))
    assert "1:01:01.24,1:01:01.50" in ass.read_text(encoding="utf-8")
    assert "01:01:01,235 --> 01:01:01,500" in srt.read_text(encoding="utf-8")
    with pytest.raises(MediaError) as error:
        export_sidecar(track, str(ass))
    assert error.value.code == "output_exists"
    assert not list(environment.directory("tmp").iterdir())


def test_real_final_resolution_color_occurrence_timing_and_alpha(environment):
    source, destination = (environment.directory("clips") / name for name in ("source.mp4", "captioned.mp4"))
    render_media(["-f", "lavfi", "-i", "color=c=0x808080:s=1080x1920:r=30:d=2",
                  "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
                  "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"], str(source), required=("video", "audio"))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    track = track_from_entries([word(1, "Go,", 200_001, 411_001), word(2, "go!", 600_001, 830_001),
        {"text": "Élodie paid $42.", "start_us": 1_200_000, "end_us": 1_800_000}], 2_000_000,
        protected_areas=[ProtectedArea(x=0, y=.8, width=1, height=.2)])
    burn_captions(str(source), track, str(destination))
    metadata = probe_media(destination)
    assert (metadata.video.width, metadata.video.height) == (1080, 1920)
    assert metadata.audio and abs(metadata.duration_us - 2_000_000) < 34_000
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    layout = layout_group(track.groups[0], track, 1080, 1920)
    capture = cv2.VideoCapture(str(destination))
    yellow, frames = [], {}
    try:
        index = 0
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mask = (rgb[:, :, 0] > 190) & (rgb[:, :, 1] > 160) & (rgb[:, :, 2] < 80)
            yellow.append(int(mask.sum()))
            if index in {0, 9, 15, 21, 39, 57}:
                frames[index] = rgb
            if mask.any():
                ys, xs = np.nonzero(mask)
                assert xs.min() >= 64 and xs.max() < 1016 and ys.min() >= 120 and ys.max() < 1536
            index += 1
    finally:
        capture.release()
    assert len(yellow) == 60
    # First eligible output frame after the absolute ASS boundary, within one frame.
    assert [i for i, count in enumerate(yellow) if count > 50] == [*range(7, 13), *range(19, 26)]
    def centroid(frame):
        mask = (frame[:, :, 0] > 190) & (frame[:, :, 1] > 160) & (frame[:, :, 2] < 80)
        return np.nonzero(mask)[1].mean()
    assert centroid(frames[9]) < 540 < centroid(frames[21])  # Same spelling, different occurrence.
    # Dark, partially transparent background remains; its black stroke is not keyed out.
    x, y = layout.x + 8, layout.y + 8
    assert 35 < frames[9][y, x].mean() < 60
    region = frames[9][layout.y:layout.y + layout.height, layout.x:layout.x + layout.width]
    assert (region.max(axis=2) < 20).sum() > 100
    assert frames[0].std() < 2 and frames[57].std() < 2
    assert yellow[15] == 0 and frames[15].std() > 2  # Pause retains text without active word.
    assert yellow[39] == 0 and frames[39].std() > 2  # Coarse captions have no highlight.
    assert not list(environment.directory("tmp").iterdir())


def test_both_legacy_short_paths_pass_canonical_timing_to_the_same_renderer(environment, monkeypatch):
    import script_generator
    import scene_analyzer
    import scene_video_builder
    import app.worker.workflows as workflows
    from app.storage.asset_service import AssetService
    from app.storage.database import Database
    from app.storage.repository import Repository
    from app.storage.job_service import JobService
    from app.worker.contracts import StageOutput
    from app.worker.runtime import Worker
    import app.media.export as exporter

    source = environment.directory("clips") / "background.mp4"
    audio = environment.directory("clips") / "narration.wav"
    render_media(["-f", "lavfi", "-i", "color=c=gray:s=1080x1920:r=30:d=1",
                  "-c:v", "libx264", "-pix_fmt", "yuv420p"], str(source))
    render_media(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                  "-c:a", "pcm_s16le"], str(audio), required=("audio",))
    entries = [word(1, "Go,", 100_003, 231_111), word(2, "go!", 400_009, 720_001)]
    observed = []
    original_render = exporter.render_sequence
    def caption(sequence, paths, output, **kwargs):
        track = kwargs.get("captions")
        if track is not None:
            observed.append([(w.id, w.timeline.start_us, w.timeline.end_us) for g in track.groups for w in g.words])
        return original_render(sequence, paths, output, **kwargs)
    def scenes(plan, narration, work, output, *, captions=None):
        from app.domain.export import ExportSpec
        return exporter.render_source(str(source), output, ExportSpec(duration_us=captions.duration_us),
                                      audio_path=narration, captions=captions)
    monkeypatch.setattr(script_generator, "generate_script", lambda *args: "Go, go!")
    monkeypatch.setattr(scene_analyzer, "analyze_script_into_scenes", lambda *args: [{"duration": 1}])
    monkeypatch.setattr(scene_video_builder, "build_script_video", scenes)
    monkeypatch.setattr(exporter, "render_sequence", caption)
    database = Database(environment.data_dir)
    database.upgrade()
    try:
        repo = Repository(database)
        background, narration = AssetService(repo).import_source_path(source), AssetService(repo).import_source_path(audio)
        monkeypatch.setattr(workflows, "narration", lambda context: StageOutput(artifact_ids=[narration.id],
            data={"script": "Go, go!", "audio_asset_id": narration.id, "duration_us": 1_000_000,
                  "entries": entries, "caption_timing": "word"}))
        service = JobService(repo)
        first = service.submit_creation("template_video", {"source_asset_id": background.id, "template": "facts", "topic": "fixture", "voice": "guy"})
        second = service.submit_creation("script_video", {"script": "Go, go!", "voice": "guy"})
        worker = Worker(repo)
        for _ in range(6):
            assert worker.run_once()
        assert repo.get_job(first.id).state == repo.get_job(second.id).state == "completed"
    finally:
        database.close()
    expected = [(e["id"], e["start_us"], e["end_us"]) for e in entries]
    assert observed == [expected, expected]

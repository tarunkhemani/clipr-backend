"""Decoded screen-result clearance on both sides of a captioned cut."""
import json
from fractions import Fraction

import cv2
import numpy as np
import pytest

from app.domain.export import ExportSpec
from app.domain.timeline import CaptionStyle, Interval, ProtectedArea
from app.media.captions import track_from_entries
from app.media.errors import MediaError
from app.media.export import render_source
from app.media.framing import project_protected_area
from app.media.preview import preview_spec, render_preview
from app.media.probe import MediaStream
from app.media.render_capture import capture_renders, path_key
from app.storage.asset_service import AssetService, sha256_file
from app.storage.shot_service import ShotService
from app.media.subject_tracking import observe_cuts
from app.media.shot_framing import plan_clip
from test_shot_analysis import subjects
from test_worker import repo
from tools.generate_shot_fixture import screen_source


def observable_pixels(path):
    frames = []
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        while (result := capture.read())[0]:
            blue, green, red = cv2.split(result[1])
            digit = (green > 140) & (red < 100) & (blue < 100)
            caption = (blue > 125) & (red > 125) & (green < 100)
            frames.append({"digit": int(np.count_nonzero(digit)),
                           "caption": cv2.boundingRect(caption.astype(np.uint8))})
    finally:
        capture.release()
    return frames


@pytest.mark.parametrize("cutaway", [False, True])
def test_lowered_screen_result_and_two_line_caption_stay_clear(repo, tmp_path, monkeypatch, cutaway):
    path = tmp_path / "lowered-source.mp4"
    screen_source(path, "localized", digit_offset=51, cutaway=cutaway)
    asset = AssetService(repo).import_source_path(path)
    _, record, proxy, proxy_path, frame_map = ShotService(repo).create(asset)
    assert [cut.source_us for cut in record.cuts] == ([2_400_000] if cutaway else [])
    monkeypatch.setattr("app.media.subject_tracking.haar_boxes", subjects)
    cut = Interval(start_us=400_000, end_us=3_600_000)
    citations = [{"ref": "reading", "source": {"start_us": 1_740_000, "end_us": 2_200_000}}]
    shots, = observe_cuts(proxy_path, proxy, frame_map, record, [cut], citations=[citations])
    spec = ExportSpec(width=540, height=960, duration_us=3_200_000)
    layouts = plan_clip(shots, proxy.geometry, spec, record.uncertain, protect_screen_result=True)
    assert layouts[0]["reason"] == "steady_screen_result"
    region, = layouts[0]["caption_regions"]
    assert region["source"]["start_us"] >= 2_000_000
    style = CaptionStyle(background_color="#D000D0", background_opacity=1)
    cues = [{"start": start, "end": end, "text": "Watch the reading change right here"}
            for start, end in [(.2, .9), (1.5, 2.3), (2.4, 3.)]]
    # The untimed exclusion and the timed result jointly constrain the second band.
    track = track_from_entries(cues, spec.duration_us, style=style,
        protected_areas=[ProtectedArea(x=0, y=.43, width=1, height=.12)])
    output_dir = repo.store.root / "clips"
    exact, draft, baseline, clean, clean_draft = [output_dir / f"caption-{part}.mp4"
        for part in ("exact", "draft", "baseline", "clean", "clean-draft")]
    legacy_layouts = [{key: value for key, value in layout.items() if key != "caption_regions"} for layout in layouts]
    render_source(path, clean, spec, source_start_us=cut.start_us, shot_layouts=layouts)
    render_source(path, baseline, spec, source_start_us=cut.start_us, shot_layouts=legacy_layouts, captions=track)
    with capture_renders() as records:
        render_source(path, exact, spec, source_start_us=cut.start_us, shot_layouts=layouts, captions=track)
    recipe = records[path_key(exact)]
    exclusion, = recipe["caption_exclusions"]
    assert exclusion.timeline.start_us == region["source"]["start_us"] - cut.start_us
    render_preview(recipe["sequence"], recipe["paths"], draft, export_spec=spec, captions=track,
                   caption_exclusions=recipe["caption_exclusions"], caption_canvas=(spec.width, spec.height))
    render_preview(recipe["sequence"], recipe["paths"], clean_draft, export_spec=spec)

    values = {name: observable_pixels(video) for name, video in
              [("clean", clean), ("baseline", baseline), ("exact", exact), ("draft", draft), ("clean_draft", clean_draft)]}
    assert all(len(frames) == spec.frame_count for frames in values.values())
    preferred = values["baseline"][12]["caption"]
    placed = values["exact"][54]["caption"]
    placed_draft = values["draft"][54]["caption"]
    assert preferred[3] > 65 and placed[3] == pytest.approx(preferred[3], abs=2)
    assert (placed[1] + placed[3]) / spec.height <= .43
    reduced = preview_spec(spec, "draft")
    assert placed_draft[1] / reduced.height == pytest.approx(placed[1] / spec.height, abs=.005)
    assert placed_draft[3] / reduced.height == pytest.approx(placed[3] / spec.height, abs=.005)
    for frame in (12, 75):
        assert values["exact"][frame]["caption"] == pytest.approx(preferred, abs=2)
    for frame in range(49, 60 if cutaway else 69):
        count = values["clean"][frame]["digit"]
        assert count > 1_000
        assert values["baseline"][frame]["digit"] < count * .85
        assert values["exact"][frame]["digit"] == pytest.approx(count, rel=.02)
        assert values["draft"][frame]["digit"] == pytest.approx(values["clean_draft"][frame]["digit"], rel=.02)
    assert all(frame["caption"] == pytest.approx(placed, abs=2) for frame in values["exact"][45:69])
    if cutaway:
        assert values["clean"][59]["digit"] > 1_000 and values["clean"][60]["digit"] == 0
    if not cutaway:
        obstructed = track.model_copy(update={"protected_areas": [ProtectedArea(x=0, y=0, width=1, height=.75)]})
        with pytest.raises(MediaError, match="protected regions") as error:
            render_source(path, output_dir / "no-clear-band.mp4", spec, source_start_us=cut.start_us,
                          shot_layouts=layouts, captions=obstructed)
        assert error.value.code == "caption_safe_area_unavailable"
        assert not (output_dir / "no-clear-band.mp4").exists()
    for video in (exact, draft, baseline):
        (tmp_path / video.name).write_bytes(video.read_bytes())
    (tmp_path / "caption-evidence.json").write_text(json.dumps({"cutaway": cutaway, "layouts": layouts,
        "exclusion": exclusion.model_dump(), "source_sha256": sha256_file(path), "frames": values,
        "output_sha256": {video.name: sha256_file(video) for video in (exact, draft, baseline)}}, indent=2), encoding="utf-8")


def test_screen_region_projects_through_rotated_anamorphic_fit():
    video = MediaStream(index=0, kind="video", codec="h264", start_us=0, duration_us=1_000_000, width=320, height=180,
                        rotation=90, sample_aspect_ratio=Fraction(2))
    spec = ExportSpec(width=360, height=640, duration_us=1_000_000)
    projected = project_protected_area(video, spec, "fit", [], ProtectedArea(x=.5, y=.5, width=.5, height=.5))
    # Upright SAR is 1/2. The 180x320 source fits as a 180x640 picture at x=90.
    assert projected.x == pytest.approx(.5, abs=.01)
    assert projected.x + projected.width == pytest.approx(.75, abs=.01)
    assert projected.y == pytest.approx(.5, abs=.01)
    assert projected.y + projected.height == 1.

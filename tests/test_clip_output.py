"""How new clips are compressed and levelled, the switches, and earlier jobs and clips that keep what they had."""
from dataclasses import replace

import pytest

import clipper
from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.export import NEW_CLIP_ENCODING, ExportSpec
from app.domain.preview import PreviewRequest
from app.media import loudness
from app.media.errors import MediaError
from app.media.export import render_source
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.media.render_capture import capture_renders, path_key
from app.storage.preview_service import PreviewService
from app.worker.runtime import Worker
from app.worker.versions import workflow_versions
from test_clip_framing import clip_server, film, picture
from test_dialogue_ranking import saved_job
from test_exports import pcm, rms, sound_delay
from test_framing import environment  # noqa: F401
from test_worker import finish, repo  # noqa: F401

NEW = {"clip_encoding", "clip_loudness"}


def talk(path, level, *, seconds=6, peaks=False):
    """Bursts of noise at one level, no higher than speech, because AAC removes much of a high noise. `peaks` adds one very loud click each second."""
    sound = f"{level}*(2*random(0)-1)*lt(mod(t\\,1)\\,.7)" + ("+.9*lt(mod(t\\,1)\\,.002)" if peaks else "")
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=30:duration={seconds}",
                 "-f", "lavfi", "-i", f"aevalsrc='{sound}':s=48000:d={seconds}",
                 "-af", "lowpass=f=4000", "-c:v", "libx264", "-preset", "ultrafast",
                 "-c:a", "aac", "-b:a", "192k", str(path)])
    return path


def level(path):
    media = probe_media(path)
    return loudness.measure(path, media.audio, 0, media.duration_us)


@pytest.mark.parametrize("measured, gain_db", [
    ((-14, -3), 0), ((-20, -10), 6), ((-10, 0), -4), ((-8, 1.2), -6),
    ((-24, -4), 8.5),   # 2.5 dB of room, and at most 6 dB of peaks held back.
    ((-24, 0), 4.5), ((-40, -30), 12), ((-20, 6), 0), ((-70, -90), 0), (None, 0)])
def test_the_gain_has_a_target_and_limits(measured, gain_db):
    assert loudness.steady_gain(measured) == pytest.approx(10 ** (gain_db / 20), abs=.001) and loudness.steady_gain(measured) <= 4


def test_quiet_and_loud_clips_come_out_equally_loud(environment, tmp_path):
    results = {}
    for name, volume in (("quiet", .21), ("loud", .9)):
        source = talk(tmp_path / f"{name}.mp4", volume)
        with capture_renders() as recipes:
            item, = clipper.iter_clips(str(source), [{"start_time": 1, "end_time": 5}], [], str(environment.directory("clips")), new_id(),
                                       False, arcade_loop=None, fill_frame=False, fast_encode=True, even_loudness=True)
        assert item["status"] == "success", item
        recipe = recipes[path_key(item["output_path"])]
        results[name] = level(source), level(item["output_path"]), recipe["sequence"].audio[0].gain, recipe["spec"]
    (quiet_before, quiet, quiet_gain, spec), (loud_before, loud, loud_gain, _) = results["quiet"], results["loud"]
    assert loud_before[0] - quiet_before[0] > 12
    assert quiet[0] == pytest.approx(loudness.TARGET_LUFS, abs=1) and loud[0] == pytest.approx(loudness.TARGET_LUFS, abs=1)
    assert quiet_gain > 1 > loud_gain and max(quiet[1], loud[1]) < 0
    assert (spec.preset, spec.crf) == (NEW_CLIP_ENCODING["preset"], NEW_CLIP_ENCODING["crf"]) == ("veryfast", 16)


def test_raised_sound_never_distorts_stays_in_sync_and_keeps_its_length(environment, tmp_path):
    source, outputs = talk(tmp_path / "peaks.mp4", .05, peaks=True), {}
    spec = ExportSpec(width=96, height=64, duration_us=3_000_000, preset="ultrafast")
    for gain in (1, 2.5):
        outputs[gain] = render_source(source, str(environment.directory("clips") / f"{gain}.mp4"), spec, source_start_us=2_000_000, gain=gain)
    plain, raised = pcm(outputs[1]), pcm(outputs[2.5])
    assert level(outputs[2.5])[1] < 0 < level(outputs[1])[1] + 8  # 8 dB is 2.5 times.
    assert len(plain) == len(raised) and abs(sound_delay(raised, plain)) <= 1
    # Between the clicks the sound is simply 2.5 times as strong: it is not evened out.
    quiet_part = slice(int(.3 * 48000), int(.6 * 48000))
    assert rms(raised[quiet_part]) / rms(plain[quiet_part]) == pytest.approx(2.5, rel=.05)


def test_a_failed_measurement_does_not_cost_the_clip(environment, tmp_path, monkeypatch):
    audio = probe_media(talk(tmp_path / "talk.mp4", .1, seconds=1)).audio
    def fail(code):
        def run(*args, **options):
            raise MediaError(code, "Fixture.")
        return run
    monkeypatch.setattr(loudness, "run_process", fail("process_failed"))
    assert loudness.clip_gain(tmp_path / "talk.mp4", audio, 0, 1_000_000) == 1
    monkeypatch.setattr(loudness, "run_process", fail("process_cancelled"))
    with pytest.raises(MediaError):
        loudness.clip_gain(tmp_path / "talk.mp4", audio, 0, 1_000_000)


def test_the_switches_and_earlier_plans(monkeypatch):
    settings = get_settings()
    assert settings.clip_fast_encode and settings.clip_even_loudness
    off = replace(settings, clip_fast_encode=False, clip_even_loudness=False)
    new, old = workflow_versions("clip_extraction", settings), workflow_versions("clip_extraction", off)
    assert set(new) - set(old) == NEW and {key: new[key] for key in old} == old
    # A submitted job is compared with its own choice, whatever the switches say now.
    assert workflow_versions("clip_extraction", settings, fast_encode=False, even_loudness=False) == old
    assert workflow_versions("clip_extraction", off, fast_encode=True, even_loudness=True) == new
    assert not NEW & set(workflow_versions("export", settings))
    # The defaults describe saved records, so they stay.
    assert (ExportSpec(duration_us=1).preset, ExportSpec(duration_us=1).crf) == ("fast", 18)


@pytest.mark.parametrize("planned", [True, False])
def test_a_job_and_later_edits_keep_the_output_it_was_submitted_with(repo, tmp_path, monkeypatch, planned):
    for name in ("CLIPR_CLIP_FAST_ENCODE", "CLIPR_CLIP_EVEN_LOUDNESS"):
        monkeypatch.setenv(name, str(planned).lower())
    with clip_server(repo, tmp_path, monkeypatch, [picture(0)] * 210, False) as client:
        submitted = saved_job(client, max_clips=1, min_duration_seconds=1, max_duration_seconds=6, include_gameplay=False)
        for name in ("CLIPR_CLIP_FAST_ENCODE", "CLIPR_CLIP_EVEN_LOUDNESS"):
            monkeypatch.setenv(name, str(not planned).lower())  # The switches change only later jobs.
        get_settings.cache_clear()
        worker = Worker(repo)
        job = finish(worker, submitted["id"])
        assert job.state == "completed", job.errors
        assert (NEW <= set(worker.queue.plan_for(job.id).versions)) == planned
        clip, = client.get(f"/status/{job.id}").json()["clips"]
        identity = {"revision": job.revision, "output_asset_id": clip["asset_id"]}
        sequence = client.get(f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}/playback", params={"revision": job.revision}).json()["sequence"]
        gain = sequence["audio"][0]["gain"]
        assert (gain != 1) == planned
        review = f"/api/v1/jobs/{job.id}/clip-review"
        opened = client.get(review, params=identity).json()
        response = client.post(review + "/sequence", json={**identity, "expected_revision": opened["current_revision"],
                                                           "interval": {"start_us": 1_500_000, "end_us": 5_000_000}})
        assert response.status_code == 200, response.text
        edited = response.json()
        assert edited["sequence"]["audio"][0]["gain"] == gain
        request = PreviewRequest(revision=edited["current_revision"], sequence_id=edited["sequence"]["id"], mode="exact")
        exported = PreviewService(repo).create_export(job.project_id, request)
        assert (exported.render_spec.preset, exported.render_spec.crf) == (("veryfast", 16) if planned else ("fast", 18))

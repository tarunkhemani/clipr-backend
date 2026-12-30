"""Stills of the checked cuts: how they reach the model, what the ranking gets and why a failed look is harmless."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from PIL import Image
import pytest

import main
from app.core.settings import get_settings
from app.domain.dialogue_discovery import wire
from app.media.errors import MediaError
from app.media.moment_frames import LABEL_HEIGHT, frame_times, moment_sheet
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.providers.model_output import ModelOutputRuleError
from app.providers.text_generation import generate_text
from app.storage.asset_service import AssetService
from app.worker import style_selection
from app.worker.clip_prompts import LOOK, LOOK_RANKING
from app.worker.moment_look import seen_by_cut, seen_by_label
from app.worker.runtime import Worker
from app.worker.versions import workflow_versions
from app.worker.workflows import style_render_candidates
from test_agentrouter import KEY, MODEL, cli, settings
from test_dialogue_discovery import long_source, wired
from test_dialogue_ranking import saved_job
from test_fan_viewer import events
from test_style_delivery import PREFERENCES, enabled, saved_context
from test_style_review import kind_of, scripted_reviews
from test_style_selection import payload, stored_parts
from test_worker import finish, repo


pytestmark = pytest.mark.usefixtures("earlier_selection")


def test_sheet_holds_six_labelled_stills_from_inside_the_moment(repo, enabled, tmp_path):
    _, source, _ = enabled
    _, path = AssetService(repo).resolve(source.id)
    times = frame_times(20_000_000, 26_000_000)
    assert times == [20_500_000, 21_500_000, 22_500_000, 23_500_000, 24_500_000, 25_500_000]
    video = probe_media(path, required=("video",))
    assert moment_sheet(path, video, 20_000_000, 26_000_000, 1, tmp_path / "sheet.jpg") == 6
    with Image.open(tmp_path / "sheet.jpg") as sheet:
        assert sheet.format == "JPEG" and sheet.width <= 3 * 480 and sheet.width % 3 == 0 and sheet.height % 2 == 0
    # Past the end there is nothing to show, and no file for the model.
    assert moment_sheet(path, video, video.duration_us + 10**6, video.duration_us + 2 * 10**6, 2, tmp_path / "none.jpg") == 0
    assert not (tmp_path / "none.jpg").exists()


def red_stills(sheet):
    """How many stills on a sheet show the red shot."""
    with Image.open(sheet) as image:
        image = image.convert("RGB")
        width, height = image.width // 3, 270 + LABEL_HEIGHT
        middles = [image.getpixel((width * column + width // 2, height * row + LABEL_HEIGHT + 135))
                   for row in range(image.height // height) for column in range(3)]
    return sum(red > 150 and blue < 90 for red, _, blue in middles)


@pytest.mark.parametrize("start,length", [(10.4, .7), (16.2, .5), (3.1, 1.2), (23.3, .7)])
def test_a_quick_reaction_in_another_shot_gets_a_still(tmp_path, start, length):
    source = tmp_path / "source.mp4"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=blue:s=640x360:r=30:d=26", "-f", "lavfi", "-i",
                 "color=red:s=640x360:r=30:d=26", "-filter_complex",
                 f"[0][1]overlay=enable='between(t,{start + 1},{start + 1 + length})',noise=alls=8:allf=t", "-c:v", "libx264",
                 "-preset", "ultrafast", str(source)], timeout=60)
    media, before, after = probe_media(source), tmp_path / "before.jpg", tmp_path / "after.jpg"
    assert moment_sheet(source, media, 1_000_000, 25_000_000, 1, before) == 6 and not red_stills(before)
    assert moment_sheet(source, media, 1_000_000, 25_000_000, 1, after, reactions=True) == 9 and red_stills(after)
    assert not list(tmp_path.glob("*.mjpeg"))


def test_an_unreadable_moment_falls_back_to_even_stills(repo, enabled, tmp_path, monkeypatch):
    _, path = AssetService(repo).resolve(enabled[1].id)
    monkeypatch.setattr("app.media.moment_frames.small_frames", lambda *_: [])
    assert moment_sheet(path, probe_media(path), 8_000_000, 20_000_000, 1, tmp_path / "sheet.jpg", reactions=True) == 6


def test_one_missing_description_costs_only_that_cut():
    aliases = {"K1": "a" * 32, "K2": "b" * 32}
    found = seen_by_label(wire([{"cut_id": "K2", "seen": " A  crowd "}, {"cut_id": "K1", "seen": ""}, {"cut_id": "K9", "seen": "x"}]), aliases)
    assert found == {"b" * 32: "A crowd"} and seen_by_label(wire(found), aliases) == found
    with pytest.raises(ModelOutputRuleError):
        seen_by_label("[]", aliases)


def test_pictures_reach_the_cli_as_full_paths(cli, monkeypatch, tmp_path):
    seen = []

    def run(args, **_):
        seen.append(args)
        return events({"type": "agent_message", "text": "[]"})

    monkeypatch.setattr("app.providers.codex_text.run_supervised", run)
    monkeypatch.chdir(tmp_path)
    Path("one.jpg").write_bytes(b"x")
    options = dict(temperature=0, max_tokens=64, json_output=True, settings=cli)
    generate_text("Look", **options, images=["one.jpg"], effort="medium")
    generate_text("Read", **options)
    index = seen[0].index("-i")
    # Another option has to follow, because -i takes every value up to the next one.
    assert seen[0][index + 1:index + 3] == [str(tmp_path / "one.jpg"), "--json"]
    assert "model_reasoning_effort=medium" in seen[0] and "-i" not in seen[1]
    with pytest.raises(MediaError) as error:
        generate_text("Look", **options, images=["gone.jpg"])
    assert error.value.code == "provider_picture_missing" and len(seen) == 2


def test_other_routes_refuse_pictures(settings):
    with pytest.raises(MediaError) as error:  # This fixture uses the direct endpoint.
        generate_text("Look", temperature=0, max_tokens=64, settings=settings, images=["one.jpg"])
    assert error.value.code == "provider_configuration"
    assert "clip_look" not in workflow_versions("clip_extraction", settings, style_clips=True)


def test_the_chatgpt_login_searches_and_sends_pictures_like_agentrouter(settings, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("app.providers.codex_text.codex_completion", lambda *_, **options: seen.append(options) or "{}")
    chatgpt = replace(settings, text_provider="codex", codex_model="gpt-6.2-sol")
    generate_text("Look", temperature=0, max_tokens=64, settings=chatgpt, images=["one.jpg"], effort="low", web_search=True)
    assert (seen[0]["images"], seen[0]["effort"], seen[0]["web_search"]) == (["one.jpg"], "low", True)
    versions = workflow_versions("clip_extraction", chatgpt, style_clips=True)
    assert "clip_look" in versions and "clip_web_notes" in versions


def test_an_answer_has_to_describe_every_cut_once():
    offered = [{"cut_id": "a"}, {"cut_id": "b"}]
    good = [{"cut_id": "a", "seen": " A man\nwaves. "}, {"cut_id": "b", "seen": "Dark."}]
    assert seen_by_cut(wire(good), offered) == {"a": "A man waves.", "b": "Dark."}
    for bad in (good[:1], [*good, good[0]], [good[0], {"cut_id": "c", "seen": "x"}], [good[0], {"cut_id": "b", "seen": " "}],
                [good[0], {"cut_id": "b", "seen": "x" * 241}], [good[0], {"cut_id": ["b"], "seen": "x"}], {"a": "x"}):
        with pytest.raises(ModelOutputRuleError):
            seen_by_cut(wire(bad), offered)


@pytest.fixture
def look_job(repo, enabled, monkeypatch):
    """Run a style job over the CLI route. `look` answers the request that carries pictures."""
    client, _, _ = enabled
    for name, value in {"CLIPR_TEXT_PROVIDER": "agentrouter", "AGENTROUTER_API_KEY": KEY, "CLIPR_AGENTROUTER_TRANSPORT": "codex",
                        "CLIPR_CODEX_BINARY": "fixture-codex.exe", "CLIPR_AGENTROUTER_MODEL": MODEL}.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    active = get_settings()
    monkeypatch.setattr(main, "settings", active)

    def setup(look=None, plan=workflow_versions, answer=scripted_reviews):
        monkeypatch.setattr("app.storage.job_service.workflow_versions", plan)
        job_id = saved_job(client, **PREFERENCES)["id"]
        worker, calls = Worker(repo), []

        def run(args, *, stdin, **_):
            contents = stdin.read().decode().split("\n\n", 1)[1]
            pictures = [Path(args[index + 1]) for index, arg in enumerate(args) if arg == "-i"]
            calls.append((contents, pictures))
            if pictures:
                assert all(path.read_bytes()[:2] == b"\xff\xd8" for path in pictures) and "model_reasoning_effort=low" in args
                if look:
                    return look(contents)
            manifest = stored_parts(worker, job_id)[style_selection.MANIFEST_KEY]["data"]
            return events({"type": "agent_message", "text": answer(contents, manifest)})

        which = shutil.which
        monkeypatch.setattr(shutil, "which", lambda name, *a, **kw: name if name == active.codex_binary else which(name, *a, **kw))
        monkeypatch.setattr("app.providers.codex_text.run_supervised", run)
        job = finish(worker, job_id)
        status = client.get(f"/status/{job_id}").json()
        assert job.state == "completed" and status["clips"], job.errors
        return worker, job_id, calls, status["clips"]

    return setup


def test_ranking_and_cards_get_what_the_stills_show(look_job, repo):
    worker, job_id, calls, cards = look_job()
    looks = [(payload(contents), contents, pictures) for contents, pictures in calls if pictures]
    (asked, contents, pictures), = looks
    assert LOOK in contents and [cut["picture"] for cut in asked["cuts"]] == list(range(1, len(pictures) + 1))
    assert not any(path.exists() for path in pictures)  # The stills are gone when the request ends.
    ranked = next(contents for contents, _ in calls if kind_of(payload(contents)) == "rank")
    assert LOOK_RANKING in ranked and all(cut["seen"].endswith("shows an empty room.") for cut in payload(ranked)["cuts"])
    assert all(LOOK_RANKING not in contents for contents, _ in calls if contents != ranked)

    results = worker.queue.results(job_id)
    data = results["selection"].data
    report = data["style_review"]["look"]
    assert report["status"] == "looked" and set(report["seen"]) == {cut["cut_id"] for cut in asked["cuts"]}
    assert [card["seen"] for card in cards] == [report["seen"][item["cut_id"]] for item in data["style_review"]["ranked"]]
    source = repo.get_asset(results["import"].data["source_asset_id"])
    analysis = repo.get_speech_analysis(results["transcription"].data["analysis_id"])
    context = saved_context(worker, job_id)
    assert style_render_candidates(context, data, source, analysis) == data["candidates"]
    changed = {**data["style_review"], "look": {**report, "seen": {}}}
    with pytest.raises(MediaError):
        style_render_candidates(context, {**data, "style_review": changed}, source, analysis)


@pytest.mark.parametrize("reply", [
    lambda _: events({"type": "agent_message", "text": "[]"}),
    lambda _: SimpleNamespace(returncode=1, stdout="", stderr="unsupported image input"),
], ids=["useless-answer", "refused"])
def test_a_failed_look_leaves_the_ranking_to_the_words(look_job, reply):
    worker, job_id, calls, cards = look_job(reply)
    report = worker.queue.results(job_id)["selection"].data["style_review"]
    assert report["look"]["status"] == "failed" and report["complete"] and report["ranked"]
    ranked = next(contents for contents, _ in calls if kind_of(payload(contents)) == "rank")
    assert LOOK_RANKING not in ranked and not any("seen" in card for card in cards)


def test_jobs_planned_before_the_look_never_send_pictures(look_job):
    worker, job_id, calls, cards = look_job(
        plan=lambda workflow, settings: workflow_versions(workflow, settings, moment_look=False))
    assert "clip_look" not in worker.queue.plan_for(job_id).versions
    assert not any(pictures for _, pictures in calls)
    assert "look" not in worker.queue.results(job_id)["selection"].data["style_review"] and not any("seen" in card for card in cards)

"""Browser ownership and gameplay rendering for new and older submission formats."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest
import uvicorn

from app.beta.site import create_app
from app.beta.visitors import COOKIE
from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.export import ExportSpec
from app.media.arcade_split import GTA_ID, LEGACY_ID, STOCK_ID, SUBWAY_ID, gameplay_start_seconds, resolve_loop
from app.media.probe import binary, probe_media
from app.worker.runtime import Worker
from clipper import extract_clip as production_extract
from test_dialogue import URL
from test_dialogue_discovery import long_payload, long_source, wired
from test_dialogue_review import NEIGHBOR, SOURCE
from test_worker import finish, repo

ORIGIN = "https://clipr.test"
HEADERS = {"X-Clipr-Request": "1"}


def submit(client, key, layout=None):
    return client.post("/api/clips", headers=HEADERS, json={"youtube_url": URL, "submission_id": key,
        **({"layout": layout} if layout else {}), "min_duration_seconds": 2, "max_duration_seconds": 8, "max_clips": 1})


def test_visitor_scope_atomic_replay_limits_and_restart(repo):
    def app():
        return create_app(get_settings(), per_visitor=1, per_network=2)

    with TestClient(app(), base_url=ORIGIN) as first:
        assert first.get("/api/clips").status_code == 401
        home = first.get("/")
        assert all(value in home.headers["set-cookie"].lower() for value in ("secure", "httponly", "samesite=lax", "path=/"))
        assert first.get("/type/OFL.txt").status_code == 200
        key = new_id()
        assert first.post("/api/clips", json={}).status_code == 403
        assert first.post("/api/clips", headers=HEADERS, json={"x": "a" * 8200}).status_code == 413
        assert first.post("/api/clips", headers=HEADERS, json={"youtube_url": "https://example.com/movie", "submission_id": key}).status_code == 400
        style = first.post("/api/clips", headers=HEADERS,
                           json={"youtube_url": URL, "submission_id": key, "clip_style": "debate"})
        assert style.status_code == 422 and style.json()["error"]["code"] == "clip_style_unavailable"
        accepted = submit(first, key)
        assert accepted.status_code == 202, accepted.text
        job_id = accepted.json()["id"]
        assert submit(first, key).json()["id"] == job_id
        assert submit(first, key, "arcade").status_code == 409
        assert submit(first, key, "simple").status_code == 409
        assert submit(first, new_id()).status_code == 429
        session = first.cookies[COOKIE]
        first.cookies.clear()
        first.get("/")
        assert first.get("/api/clips").json() == []
        assert first.get(f"/api/clips/{job_id}").status_code == 404
        assert first.post(f"/api/clips/{job_id}/cancel", headers=HEADERS).status_code == 404
        assert first.get(f"/api/clips/{job_id}/files/1").status_code == 404
        assert submit(first, new_id()).status_code == 202
        first.cookies.clear()
        first.get("/")
        assert submit(first, new_id()).status_code == 429
        assert all(first.get(path).status_code == 404 for path in ("/api/v1/projects", "/capabilities", "/voices", "/docs"))
        assert all(first.post(path, headers=HEADERS).status_code == 404 for path in ("/create-short", "/script-to-video", "/api/v1/assets/upload"))
    with TestClient(app(), base_url=ORIGIN) as reopened:
        reopened.cookies.set(COOKIE, session)
        assert [item["id"] for item in reopened.get("/api/clips").json()] == [job_id]
        assert reopened.post(f"/api/clips/{job_id}/cancel", headers=HEADERS).json()["state"] == "cancelled"


def decoded(path, *options, start=0):
    seek = ["-ss", str(start)] if start else []
    return subprocess.run([binary("ffmpeg"), "-v", "error", "-threads", "1", *seek, "-i", str(path),
        *options, "-threads", "1", "-"], check=True, capture_output=True, timeout=90).stdout


@pytest.mark.parametrize(("identity", "reference_start", "reference_frames"),
                         [(LEGACY_ID, 0, 288), (STOCK_ID, 3, 318), (GTA_ID, 3, 318)],
                         ids=["saved-speedboat-wrap", "saved-gta", "gta-section"])
def test_gameplay_wraps_on_the_output_clock(repo, long_source, identity, reference_start, reference_frames):
    from app.domain.base import Rational
    from app.media.export import render_source

    spec = ExportSpec(width=270, height=480, frame_rate=Rational(numerator=24, denominator=1),
                      duration_us=13_250_000)
    path = repo.store.root / "clips" / "loop.mp4"
    render_source(str(long_source), str(path), spec, source_start_us=3_000_000, arcade_loop=identity)
    raw = ("-an", "-pix_fmt", "gray", "-f", "rawvideo")
    # Compare display luminance at the rendered panel size before downsampling both sides.
    sample = "format=gray,scale=54:38:flags=area"
    panel = decoded(path, "-vf", f"crop=270:192:0:288,{sample}", *raw)
    game = decoded(resolve_loop(identity), "-vf", f"fps=24,scale=270:192,{sample}", "-frames:v", str(reference_frames),
                   *raw, start=reference_start)
    frames = np.frombuffer(panel, np.uint8).reshape(-1, 38, 54).astype(np.int16)
    original = np.frombuffer(game, np.uint8).reshape(-1, 38, 54)
    assert len(frames) == spec.frame_count == 318 and len(original) == reference_frames
    indices = np.arange(len(frames)) % len(original)
    error = np.abs(frames - original[indices]).mean(axis=(1, 2))
    assert error.max() < 2
    for offset in (-1, 1):
        neighbor = original[(indices + offset) % len(original)]
        distinct = np.abs(original[indices].astype(np.int16) - neighbor).mean(axis=(1, 2)) > 2
        assert distinct.any() and np.all(error[distinct] < np.abs(frames[distinct] - neighbor[distinct]).mean(axis=(1, 2)))


def test_explicit_arcade_request_keeps_its_old_replay_identity(repo, monkeypatch):
    with TestClient(create_app(get_settings()), base_url=ORIGIN) as client:
        client.get("/")
        key = new_id()
        with monkeypatch.context() as old_installation:
            old_installation.setattr("app.media.arcade_split.loop_identity", lambda game=None: LEGACY_ID)
            original = submit(client, key, "arcade").json()["id"]
        assert submit(client, key, "arcade").json()["id"] == original
        fresh = submit(client, new_id(), "arcade").json()["id"]
        queue = Worker(repo).queue
        assert queue.plan_for(original).parameters["arcade_loop"] == LEGACY_ID
        assert queue.plan_for(fresh).parameters["arcade_loop"] == GTA_ID


def test_clip_only_submission_and_replay_do_not_require_the_gameplay_file(repo, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    monkeypatch.setattr("app.media.arcade_split.loop_identity", lambda game=None: pytest.fail("Clip only must not load stock footage"))
    with TestClient(main.app) as client:
        body = {"youtube_url": URL, "include_gameplay": False}
        headers = {"Idempotency-Key": "clip-only"}
        first = client.post("/process", json=body, headers=headers)
        assert first.status_code == 200, first.text
        job_id = first.json()["job_id"]
        assert Worker(repo).queue.plan_for(job_id).parameters["arcade_loop"] is None
        assert client.post("/process", json=body, headers=headers).json()["job_id"] == job_id
        assert client.post("/process", json={**body, "include_gameplay": True}, headers=headers).status_code == 409


@pytest.fixture
def public_worker_inputs(wired, monkeypatch):
    _, _, speech = wired
    speech.body = json.dumps(long_payload(SOURCE)).encode()
    monkeypatch.setenv("CLIPR_SINGLE_PASS_CLIPS", "true")
    get_settings.cache_clear()
    monkeypatch.setattr("clipper.extract_clip", production_extract)

    def choose(contents, **kwargs):
        passages = json.loads(contents.split("\nPassages:\n", 1)[1])
        line = next(row[0] for p in passages for row in p["lines"] if row[2] == NEIGHBOR)
        return SimpleNamespace(text=json.dumps([{"start_line": line,
            "end_line": line, "title": "The library", "why_viral": "A specific result",
            "viral_score": 8, "content_type": "fact"}]))

    monkeypatch.setattr("analyzer.generate_text", choose)


def test_gameplay_through_worker_and_private_downloads(repo, public_worker_inputs, tmp_path):
    receipt, audio = {}, {}
    with TestClient(create_app(get_settings()), base_url=ORIGIN) as client:
        client.get("/")
        owner = client.cookies[COOKIE]
        for layout in (None, "simple", "arcade"):
            submitted = submit(client, new_id(), layout)
            assert submitted.status_code == 202, submitted.text
            job_id = submitted.json()["id"]
            worker = Worker(repo)
            job = finish(worker, job_id)
            assert job.state == "completed", [error.model_dump() for error in job.errors]
            status = client.get("/api/clips/" + job_id).json()
            gameplay = layout != "simple"
            assert status["layout"] == ("arcade" if gameplay else "simple") and len(status["clips"]) == 1
            assert status["clips"][0]["include_gameplay"] is gameplay
            assert worker.queue.plan_for(job_id).parameters["arcade_loop"] == (GTA_ID if gameplay else None)
            cut = worker.queue.results(job_id)["selection"].data["candidates"][0]
            stock_start = gameplay_start_seconds(GTA_ID, cut["start_us"], cut["end_us"] - cut["start_us"])
            url = status["clips"][0]["url"]
            inline = client.get(url, headers={"range": "bytes=0-127"})
            assert inline.status_code == 206 and len(inline.content) == 128
            download = client.get(url + "?download=true")
            assert download.status_code == 200 and "attachment" in download.headers["content-disposition"]
            assert "private" in download.headers["cache-control"]
            path = tmp_path / f"{layout}.mp4"
            path.write_bytes(download.content)
            tags = subprocess.check_output([binary("ffprobe"), "-v", "error", "-show_entries",
                                            "format_tags=comment", "-of", "json", str(path)])
            assert json.loads(tags)["format"].get("tags", {}).get("comment") is None
            media = probe_media(path)
            assert (media.video.width, media.video.height, media.audio.codec) == (1080, 1920, "aac")
            audio[layout] = decoded(path, "-map", "0:a:0", "-f", "s16le")
            receipt[layout] = {"job": job_id, "duration_us": media.duration_us, "bytes": len(download.content),
                "sha256": hashlib.sha256(download.content).hexdigest(), "audio_sha256": hashlib.sha256(audio[layout]).hexdigest()}
            if layout is not None:
                body = {"include_gameplay": not gameplay, "expected_revision": status["revision"]}
                pending = client.post(url + "/layout", headers=HEADERS, json=body)
                assert pending.status_code == 200, pending.text
                assert pending.json()["clips"][0]["layout_state"] == "queued"
                assert client.post(url + "/layout", headers=HEADERS, json=body).json() == pending.json()
                render, = repo.list_jobs(job.project_id, kind="export")
                assert finish(worker, render.id).state == "completed"
                ready = client.get("/api/clips/" + job_id).json()
                version = ready["clips"][0]
                assert version["include_gameplay"] is not gameplay and version["layout_state"] == "ready"
                alternate = tmp_path / f"{layout}-edited.mp4"
                alternate.write_bytes(client.get(version["url"] + "?download=true").content)
                assert decoded(alternate, "-map", "0:a:0", "-f", "s16le") == audio[layout]
                edited_tags = subprocess.check_output([binary("ffprobe"), "-v", "error", "-show_entries",
                    "format_tags=comment", "-of", "json", str(alternate)])
                assert json.loads(edited_tags)["format"].get("tags", {}).get("comment") is None
                restored = client.post(url + "/layout", headers=HEADERS, json={"include_gameplay": gameplay,
                    "expected_revision": ready["revision"]}).json()
                assert restored["clips"][0]["url"] == url and client.get(url).content == download.content
                again = client.post(url + "/layout", headers=HEADERS, json={**body, "expected_revision": restored["revision"]}).json()
                assert again["clips"][0] == version and len(repo.list_jobs(job.project_id, kind="export")) == 1
            client.cookies.clear()
            client.get("/")
            assert client.get(url + "?download=true").status_code == 404
            assert client.post(url + "/layout", headers=HEADERS, json={"include_gameplay": True, "expected_revision": 1}).status_code == 404
            if layout is not None:
                assert client.get(version["url"]).status_code == 404
            client.cookies.clear()
            client.cookies.set(COOKIE, owner)
    assert audio[None] and audio[None] == audio["arcade"] == audio["simple"]

    def lower_panel(name):
        return decoded(tmp_path / name, "-vf", "crop=1080:768:0:1152,scale=108:76",
                       "-frames:v", "12", "-pix_fmt", "gray", "-f", "rawvideo")

    crop = lower_panel("arcade.mp4")
    ref = decoded(resolve_loop(GTA_ID), "-vf", "scale=108:76", "-frames:v", "12", "-pix_fmt", "gray",
                  "-f", "rawvideo", start=stock_start)
    difference = np.abs(np.frombuffer(crop, np.uint8).astype(float) - np.frombuffer(ref, np.uint8))
    assert len(crop) == 108 * 76 * 12 and difference.mean() < 4
    for name, has_gameplay in (("simple-edited.mp4", True), ("arcade-edited.mp4", False), ("simple.mp4", False)):
        error = np.abs(np.frombuffer(lower_panel(name), np.uint8).astype(float) - np.frombuffer(ref, np.uint8)).mean()
        if has_gameplay:
            assert error < 4
        else:
            assert error > 12
        receipt[name] = {"lower_panel_mean_luma_error": float(error)}
    for edited, expected in (("simple-edited.mp4", "arcade.mp4"), ("arcade-edited.mp4", "simple.mp4")):
        options = ("-vf", "scale=108:192:flags=area", "-an", "-pix_fmt", "gray", "-f", "rawvideo")
        frames = np.frombuffer(decoded(tmp_path / edited, *options), np.uint8).astype(int).reshape(-1, 192, 108)
        reference = np.frombuffer(decoded(tmp_path / expected, *options), np.uint8).reshape(frames.shape)
        error = np.abs(frames - reference).mean(axis=(1, 2)).max()
        assert error < 1
        receipt[edited].update(frames=len(frames), max_frame_error_vs_direct_layout=float(error))
    receipt["arcade_lower_panel_mean_luma_error"] = float(difference.mean())
    (tmp_path / "verification.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


@pytest.mark.parametrize("gameplay", [False, True], ids=["clip-only", "with-gameplay"])
def test_caption_choices_match_direct_mp4s_in_both_directions(repo, public_worker_inputs, tmp_path, gameplay):
    worker = Worker(repo)
    videos = {}
    with TestClient(create_app(get_settings()), base_url=ORIGIN) as client:
        client.get("/")
        for captioned in (True, False):
            body = {"youtube_url": URL, "submission_id": new_id(), "include_gameplay": gameplay,
                    "include_captions": captioned, "max_clips": 1, "min_duration_seconds": 2, "max_duration_seconds": 8}
            submitted = client.post("/api/clips", headers=HEADERS, json=body)
            assert submitted.status_code == 202, submitted.text
            job = finish(worker, submitted.json()["id"])
            assert job.state == "completed", job.errors
            assert worker.queue.plan_for(job.id).parameters["include_captions"] is captioned
            assert client.post("/api/clips", headers=HEADERS, json={**body, "include_captions": not captioned}).status_code == 409
            status_url = f"/api/clips/{job.id}"
            initial = client.get(status_url).json()
            clip, = initial["clips"]
            assert clip["include_captions"] is captioned and clip["include_gameplay"] is gameplay and clip["editable"]
            change = {"expected_revision": initial["revision"], "include_captions": not captioned}
            pending = client.post(clip["url"] + "/layout", headers=HEADERS, json=change)
            assert pending.status_code == 200, pending.text
            assert pending.json()["clips"][0]["layout_state"] == "queued"
            assert client.post(clip["url"] + "/layout", headers=HEADERS, json=change).json() == pending.json()
            render, = repo.list_jobs(job.project_id, kind="export")
            done = finish(worker, render.id)
            assert done.state == "completed", done.errors
            assert not worker.queue.usage(done.id).calls
            assert bool(repo.get_export(done.export_ids[0]).caption_sidecars) is (not captioned)
            ready = client.get(status_url).json()
            edited, = ready["clips"]
            assert edited["layout_state"] == "ready" and edited["include_captions"] is not captioned
            assert edited["include_gameplay"] is gameplay and edited["url"] != clip["url"]
            for kind, item in (("original", clip), ("edit", edited)):
                download = client.get(item["url"] + "?download=true")
                assert download.status_code == 200 and "attachment" in download.headers["content-disposition"]
                path = tmp_path / f"{captioned}-{kind}.mp4"
                path.write_bytes(download.content)
                picture = decoded(path, "-vf", "scale=108:192:flags=area", "-an", "-pix_fmt", "gray", "-f", "rawvideo")
                sound = decoded(path, "-map", "0:a:0", "-f", "s16le")
                assert picture and sound
                videos[captioned, kind] = (np.frombuffer(picture, np.uint8).astype(int).reshape(-1, 192, 108), sound)
            restored = client.post(clip["url"] + "/layout", headers=HEADERS, json={
                "expected_revision": ready["revision"], "include_captions": captioned}).json()
            assert restored["clips"] == initial["clips"] and len(repo.list_jobs(job.project_id, kind="export")) == 1
            reused = client.post(clip["url"] + "/layout", headers=HEADERS, json={
                **change, "expected_revision": restored["revision"]}).json()
            assert reused["clips"] == ready["clips"] and len(repo.list_jobs(job.project_id, kind="export")) == 1
    for captioned in (True, False):
        direct, audio = videos[captioned, "original"]
        edited, other_audio = videos[not captioned, "edit"]
        assert audio == other_audio == videos[not captioned, "original"][1]
        assert np.abs(direct - edited).mean(axis=(1, 2)).max() < 1
    assert np.abs(videos[True, "original"][0] - videos[False, "original"][0]).max() > 80


def run_phone_browser(repo, app, probe, tmp_path):
    worker = Worker(repo)
    stop = threading.Event()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        web = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        runner = threading.Thread(target=worker.run, args=(stop,), daemon=True)
        web.start()
        runner.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.05)
            assert server.started
            probe = Path(__file__).resolve().parents[2] / "review" / probe
            browser = subprocess.run(["node", str(probe), f"http://127.0.0.1:{port}", str(tmp_path)],
                                     capture_output=True, text=True, timeout=330)
            assert browser.returncode == 0, browser.stderr
        finally:
            stop.set()
            server.should_exit = True
            web.join(timeout=15)
            runner.join(timeout=30)


@pytest.mark.skipif(not os.getenv("CLIPR_PLAYWRIGHT_MODULE"), reason="Needs the configured Playwright and Chrome")
def test_public_phone_browser(repo, public_worker_inputs, tmp_path):
    run_phone_browser(repo, create_app(get_settings()), "beta/browser.mjs", tmp_path)


@pytest.mark.skipif(not os.getenv("CLIPR_PLAYWRIGHT_MODULE"), reason="Needs the configured Playwright and Chrome")
def test_workspace_layout_browser(repo, public_worker_inputs, monkeypatch, tmp_path):
    import main
    monkeypatch.setattr(main, "settings", get_settings())
    run_phone_browser(repo, main.app, "check-gameplay-choice.mjs", tmp_path)


def test_subway_queue_render_and_edit(repo, public_worker_inputs, tmp_path):
    from app.domain.clip_review import ClipOutputOptions, ClipReviewEdit
    from app.storage.clip_output_service import ClipOutputService
    from app.storage.clip_review_service import ClipReviewService
    from app.storage.playback_service import PlaybackService

    with TestClient(create_app(get_settings()), base_url=ORIGIN) as client:
        client.get("/")
        body = dict(youtube_url=URL, submission_id=new_id(), include_gameplay=True, gameplay="subway",
                    min_duration_seconds=2, max_duration_seconds=8, max_clips=1)
        assert client.post("/api/clips", headers=HEADERS, json={**body, "gameplay": "other"}).status_code == 422
        job_id = client.post("/api/clips", headers=HEADERS, json=body).json()["id"]
        assert client.post("/api/clips", headers=HEADERS, json={**body, "gameplay": "gta"}).status_code == 409
        worker = Worker(repo)
        assert worker.queue.plan_for(job_id).parameters["arcade_loop"] == SUBWAY_ID
        job = finish(worker, job_id)
        assert job.state == "completed", job.errors
        output, = next(s.artifact_ids for s in job.stages if s.name == "render")
        recipe = PlaybackService(repo)._recipe(job, output)
        assert recipe.gameplay_rate == "3/2" and recipe.sequence.arcade_loop == SUBWAY_ID
        service = ClipOutputService(client.app.state.jobs)
        original = service.read(job, output)
        assert original.gameplay_rate == "3/2"
        url = client.get("/api/clips/" + job_id).json()["clips"][0]["url"]
        path = tmp_path / "subway.mp4"
        path.write_bytes(client.get(url + "?download=true").content)
        assert probe_media(path).audio
        start = gameplay_start_seconds(SUBWAY_ID, recipe.sequence.items[0].source.start_us, recipe.spec.duration_us)
        raw = ("-an", "-pix_fmt", "gray", "-f", "rawvideo")
        panel = decoded(path, "-vf", "crop=1080:768:0:1152,scale=108:76", "-frames:v", "30", *raw)
        ref = decoded(resolve_loop(SUBWAY_ID), "-vf", "scale=108:76", "-frames:v", "45", *raw, start=start)
        frames = np.frombuffer(panel, np.uint8).reshape(30, -1).astype(float)
        source = np.frombuffer(ref, np.uint8).reshape(45, -1)
        assert np.abs(frames - source[np.arange(30) * 3 // 2]).mean() < 4
        assert np.abs(frames - source[:30]).mean() > 6
        normal = service.change(job, output, ClipOutputOptions(expected_revision=original.current_revision, gameplay_rate="1/1"))
        assert normal.state == "queued"
        restored = service.change(job, output, ClipOutputOptions(expected_revision=normal.current_revision, gameplay_rate="3/2"))
        assert restored.state == "ready" and restored.media_asset_id == output
        changed = ClipReviewService(repo).edit(job.id, ClipReviewEdit(revision=job.revision,
            expected_revision=restored.current_revision, output_asset_id=output, gameplay="gta",
            interval=recipe.sequence.items[0].source))
        assert changed.sequence.arcade_loop == GTA_ID and changed.gameplay_rate == "1/1"

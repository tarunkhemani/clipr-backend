"""Review edits use the retained source across shot, caption and revision boundaries."""
from contextlib import closing
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.dialogue_discovery import wire
from app.domain.output_transform import OutputRates
from app.domain.timeline import CaptionCue, CaptionStyle, Interval, ReviewedCut, Sequence, SequenceItem, Transcript, Word
from app.media.captions import track_from_sequence
from app.media.clip_edit import retimed_cues, reviewed_shots
from app.media.probe import validate_media
from app.storage.asset_service import AssetService
from app.storage.clip_review_service import ClipReviewService
from app.storage.database import Database
from app.storage.repository import Repository
from app.worker.runtime import Worker
from app.worker.whole_transcript import TRANSCRIPT_PROMPT
from test_dialogue_discovery import LONG_ANSWER, QUALIFICATION, QUESTION, long_payload, long_source, wired
from test_dialogue_ranking import BRIEF, saved_job
from test_worker import finish, media, repo


def test_uploaded_clip_reopens_without_speech_and_exports_original_streams(repo, media, monkeypatch):
    import main

    def unexpected(*args, **kwargs):
        raise AssertionError("Manual clip review must use only the uploaded video")

    monkeypatch.setattr(main, "settings", get_settings())
    monkeypatch.setattr(AssetService, "import_youtube", unexpected)
    monkeypatch.setattr("app.storage.speech_service.SpeechService.create", unexpected)
    with TestClient(main.app) as client:
        for name, has_audio in (("landscape_audio.mp4", True), ("narrow_silent.mp4", False)):
            project = client.post("/api/v1/projects", json={"name": name, "kind": "clips"}).json()
            original = media / name
            with original.open("rb") as stream:
                response = client.post("/api/v1/assets/upload", files={"file": (name, stream)})
            assert response.status_code == 201, response.json()
            source = response.json()
            path = f"/api/v1/projects/{project['id']}"
            draft = client.put(path + "/draft", json={"name": name, "save_id": new_id(), "expected_revision": 1,
                "draft": {"kind": "clips", "source_asset_id": source["id"], **({} if has_audio else {"include_gameplay": False})}})
            assert draft.status_code == 200, draft.json()
            request = {"expected_revision": 2, "idempotency_key": "prepare-upload"}
            receipt = client.post(path + "/creations", json=request)
            assert receipt.status_code == 202, receipt.json()
            assert client.post(path + "/creations", json=request).json() == receipt.json()
            worker = Worker(repo)
            job = finish(worker, receipt.json()["id"])
            assert job.state == "completed" and job.outcome == "manual_ready"
            assert not job.transcription_ids and not worker.queue.usage(job.id).calls
            review = f"/api/v1/jobs/{job.id}/clip-review"
            before = client.get(review, params={"revision": job.revision}).json()
            assert before["source_asset"] == source and before["analysis_id"] is None
            assert before["include_gameplay"] is has_audio
            interval = {"start_us": 40_000, "end_us": 760_000}
            edit = {"revision": job.revision, "expected_revision": before["current_revision"], "interval": interval,
                    "manual_framing": {"mode": "fit"}}
            response = client.post(review + "/sequence", json=edit)
            assert response.status_code == 200, response.json()
            edited = response.json()
            sequence = edited["sequence"]
            assert sequence.get("arcade_loop") == worker.queue.plan_for(job.id).parameters["arcade_loop"]
            assert edited["include_gameplay"] == bool(sequence.get("arcade_loop"))
            assert sequence["reviewed_cut"]["source"] == interval and not sequence["reviewed_cut"]["captions_enabled"]
            assert edited["captions"] is None and bool(sequence["audio"]) == has_audio
            assert client.post(review + "/sequence", json=edit).json() == edited
            first_revision = edited["current_revision"]
            speed = client.post(review + "/sequence", json={**edit, "expected_revision": first_revision, "gameplay_rate": "5/4"})
            if has_audio:
                assert speed.status_code == 200, speed.text
                edited = speed.json()
                assert edited["gameplay_rate"] == "5/4" and edited["sequence"] == sequence
                before_hashes = repo.hashes(project["id"], first_revision)
                assert {key for key, value in repo.hashes(project["id"], edited["current_revision"]).items()
                        if value != before_hashes[key]} == {f"render:{sequence['id']}"}
            else:
                assert speed.status_code == 422 and speed.json()["error"]["code"] == "gameplay_speed_without_panel"
            faster = client.post(review + "/sequence", json={**edit, "expected_revision": edited["current_revision"],
                "clip_rate": "3/2"})
            assert faster.status_code == 200, faster.text
            edited = faster.json()
            assert edited["sequence"] == sequence and edited["clip_rate"] == "3/2"
            assert edited.get("gameplay_rate", "1/1") == ("5/4" if has_audio else "1/1")
            with closing(Database(repo.store.root)) as db:
                reopened = Repository(db)
                assert ClipReviewService(reopened).read(job.id, job.revision).model_dump(mode="json") == edited
                response = client.post("/api/v1/jobs", json={"kind": "export", "project_id": project["id"],
                    "revision": edited["current_revision"], "sequence_id": sequence["id"], "idempotency_key": "export-upload"})
                assert response.status_code == 202, response.json()
                export = finish(Worker(reopened), response.json()["id"])
                assert export.state == "completed", export.errors
                record = reopened.get_export(export.export_ids[0])
                assert not record.caption_sidecars
                assert reopened.exported_rates(record) == OutputRates("3/2", "5/4" if has_audio else "1/1")
                if has_audio:
                    versions = {**record.dependency_versions, "renderer": record.renderer_version, "preset": record.preset_version}
                    key = f"render:{sequence['id']}"
                    gameplay_hash = reopened.hashes(project["id"], edited["current_revision"], versions, ignore_clip_rate=True)[key]
                    assert reopened.exported_rates(record.model_copy(update={"input_hash": gameplay_hash})) == OutputRates(gameplay_rate="5/4")
                    legacy_hash = reopened.hashes(project["id"], first_revision, versions)[key]
                    assert reopened.exported_rates(record.model_copy(update={"input_hash": legacy_hash})) == OutputRates()
                _, result_path = AssetService(reopened).resolve(record.asset_id)
                video = validate_media(result_path, required=("video", "audio") if has_audio else ("video",))
                assert (video.audio is not None) == has_audio
                assert video.video.duration_us == 500_000
                if has_audio:
                    assert video.audio.duration_us == 480_000
            if has_audio:
                old = client.get(f"{path}/revisions/{first_revision}").json()
                restored = client.post(f"{path}/revisions", json={"expected_revision": edited["current_revision"],
                    "snapshot": old["snapshot"], "restore_from_revision": first_revision})
                assert restored.status_code == 201, restored.text
                restored_review = client.get(review, params={"revision": job.revision}).json()
                assert "gameplay_rate" not in restored_review and "clip_rate" not in restored_review
                assert repo.hashes(project["id"], restored.json()["revision"]) == before_hashes
            assert client.get(f"/api/v1/assets/{source['id']}/content").content == original.read_bytes()
from test_whole_transcript import DETAILS


def test_measured_word_can_cross_the_split_between_proposal_and_extension():
    source_id, sequence_id, word_id = new_id(), new_id(), new_id()
    captured, source = Interval(start_us=0, end_us=400_000), Interval(start_us=0, end_us=800_000)
    word = Word(id=word_id, text="winter", source=Interval(start_us=100_000, end_us=600_000))
    transcript = Transcript(id=new_id(), asset_id=source_id, timing_granularity="word", text=word.text, words=[word])
    prior = CaptionCue(id=new_id(), text="Winter.", word_ids=[word_id], timeline=Interval(start_us=100_000, end_us=400_000))
    shot = SequenceItem(id=new_id(), asset_id=source_id, source=captured, timeline=captured, framing="fill")
    items = reviewed_shots([shot], source, sequence_id, source_id)
    cues = retimed_cues(transcript, source, sequence_id, CaptionStyle(), captured, [prior])
    sequence = Sequence(id=sequence_id, duration_us=800_000, items=items, captions=cues,
        reviewed_cut=ReviewedCut(job_id=new_id(), analysis_id=new_id(), source_asset_id=source_id,
                                 source=source, captions_enabled=True))
    track, warnings = track_from_sequence(sequence, [transcript])
    assert len(items) == 2 and items[0] == shot and items[1].framing == "fit"
    assert track.groups[0].id == prior.id and track.groups[0].text == "Winter."
    assert track.groups[0].words[0].id == word.id and track.groups[0].words[0].timeline == word.source
    assert not warnings and transcript.words[0].text == "winter"


def test_uploaded_audio_can_opt_into_captions_and_hide_them_after_saving(repo, media, monkeypatch):
    import main
    from test_speech import FakeProvider

    provider = FakeProvider()
    monkeypatch.setattr("app.storage.speech_service.GroqTranscriptionProvider", lambda: provider)
    monkeypatch.setattr(main, "settings", get_settings())
    source = AssetService(repo).import_source_path(media / "landscape_audio.mp4")
    with TestClient(main.app) as client:
        project = client.post("/api/v1/projects", json={"name": "Captioned upload", "kind": "clips"}).json()
        path = f"/api/v1/projects/{project['id']}"
        draft = client.put(path + "/draft", json={"expected_revision": 1, "save_id": new_id(), "name": project["name"],
            "draft": {"kind": "clips", "source_asset_id": source.id, "include_captions": True}})
        assert draft.status_code == 200, draft.text
        created = client.post(path + "/creations", json={"expected_revision": 2, "idempotency_key": "caption-upload"})
        assert created.status_code == 202, created.text
        job = finish(Worker(repo), created.json()["id"])
        assert job.outcome == "manual_ready", job.errors
        review = f"/api/v1/jobs/{job.id}/clip-review"
        initial = client.get(review, params={"revision": job.revision}).json()
        assert initial["include_captions"] and initial["analysis_id"] in job.transcription_ids
        edit = {"revision": job.revision, "expected_revision": initial["current_revision"],
                "interval": {"start_us": 0, "end_us": 1_000_000}, "gameplay_rate": "3/2", "clip_rate": "3/2"}
        saved = client.post(review + "/sequence", json=edit)
        assert saved.status_code == 200, saved.text
        track = saved.json()["captions"]
        assert track["groups"] and track["style"]["look"] == "big-yellow"
        edit.pop("gameplay_rate")
        edit.pop("clip_rate")
        hidden = client.post(review + "/sequence", json={**edit, "include_captions": False,
            "expected_revision": saved.json()["current_revision"]}).json()
        assert hidden["captions"] is None and not hidden["include_captions"]
        assert hidden["gameplay_rate"] == hidden["clip_rate"] == "3/2"
        restored = client.post(review + "/sequence", json={**edit, "include_captions": True,
            "expected_revision": hidden["current_revision"]}).json()
        assert restored["captions"] == track and restored["gameplay_rate"] == restored["clip_rate"] == "3/2"
        assert len(provider.calls) == 1
        sequence_id = restored["sequence"]["id"]
        request = {"project_id": project["id"], "revision": restored["current_revision"], "sequence_id": sequence_id}
        preview = client.post(path + "/previews", json={"revision": request["revision"], "sequence_id": sequence_id, "mode": "exact"})
        assert preview.status_code == 201, preview.text
        response = client.post("/api/v1/jobs", json={**request, "kind": "export", "idempotency_key": "captioned-speed"})
        assert response.status_code == 202, response.text
        exported = finish(Worker(repo), response.json()["id"])
        assert exported.state == "completed", exported.errors
        record = repo.get_export(exported.export_ids[0])
        assert repo.get_asset(record.asset_id).sha256 == repo.get_asset(preview.json()["asset_id"]).sha256
        manifest = client.get(f"/api/v1/jobs/{exported.id}/outputs/{record.asset_id}/playback",
                              params={"revision": record.revision})
        assert manifest.status_code == 200, manifest.text
        playback = manifest.json()
        assert playback["clip_rate"] == "3/2" and playback["output_duration_us"] == 666_667
        assert playback["sequence"]["duration_us"] == 1_000_000
        assert playback["captions"]["duration_us"] == 666_667 and playback["captions_burned"]
        for canonical, timed in zip(track["groups"], playback["captions"]["groups"], strict=True):
            assert canonical["word_ids"] == timed["word_ids"] and canonical["text"] == timed["text"]
            assert timed["timeline"] == {key: (source * 2 + 2) // 3 for key, source in canonical["timeline"].items()}
        from app.domain.captions import CaptionTrack
        from app.media.ass_captions import render_srt
        for extension in ("ass", "srt"):
            sidecar = client.get(f"/api/v1/exports/{record.id}/captions/{extension}")
            assert sidecar.status_code == 200, sidecar.text
            if extension == "srt":
                assert sidecar.text == render_srt(CaptionTrack.model_validate(playback["captions"]))
            else:
                assert "\\fnAnton" in sidecar.text


def test_trim_preserves_reviewed_phrase_splits_on_the_original_clock():
    source_id, sequence_id = new_id(), new_id()
    phrase = Interval(start_us=13_000_000, end_us=19_000_000)
    transcript = Transcript(id=new_id(), asset_id=source_id, timing_granularity="segment",
        text="Let it happen and you will see.", segments=[phrase], segment_texts=["Let it happen and you will see."])
    previous = Interval(start_us=10_000_000, end_us=20_000_000)
    first = CaptionCue(id=new_id(), text="Let it happen", timeline=Interval(start_us=3_000_000, end_us=6_100_000))
    second = CaptionCue(id=new_id(), text="and you will see.", timeline=Interval(start_us=6_100_000, end_us=9_000_000))
    for start, expected in ((14_000_000, [(first.id, first.text, 0, 2_100_000), (second.id, second.text, 2_100_000, 4_000_000)]),
                            (17_000_000, [(second.id, second.text, 0, 1_000_000)])):
        cues = retimed_cues(transcript, Interval(start_us=start, end_us=18_000_000), sequence_id,
                            CaptionStyle(), previous, [first, second])
        assert [(c.id, c.text, c.timeline.start_us, c.timeline.end_us) for c in cues] == expected
        assert all(not c.word_ids for c in cues)


def test_review_extends_a_captured_proposal_then_frames_and_previews_the_same_sequence(repo, wired, monkeypatch):
    import main

    client, source, speech = wired
    sibling_text = "The second library put the returns bin outside the door so visitors could bring books back after closing time."
    speech.body = wire(long_payload([(111, 118, QUESTION), (120, 145, LONG_ANSWER), (147, 153, QUALIFICATION),
                                    (207, 241, sibling_text)])).encode()
    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "true")
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())

    def choose(contents, **kwargs):
        payload = json.loads(contents[len(TRANSCRIPT_PROMPT):])
        assert payload["lines"][2][-1] == QUALIFICATION
        return SimpleNamespace(text=wire([
            {**DETAILS, "setup": "L1", "anchor": "L2", "payoff": "L2"},
            {**DETAILS, "title": "After-hours returns", "setup": "L4", "anchor": "L4", "payoff": "L4"},
        ]))

    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", choose)
    submitted = saved_job(client, audience=BRIEF, min_duration_seconds=30, max_duration_seconds=50, max_clips=2, include_gameplay=False)
    worker = Worker(repo)
    job = finish(worker, submitted["id"])
    assert job.state == "completed", job.errors
    first, sibling = client.get(f"/status/{job.id}").json()["clips"]
    original = client.get(first["download_url"]).content
    sibling_bytes = client.get(sibling["download_url"]).content
    review_path = f"/api/v1/jobs/{job.id}/clip-review"
    identity = {"revision": job.revision, "output_asset_id": first["asset_id"]}
    view = client.get(review_path, params=identity).json()
    assert view["include_gameplay"] is False and view["sequence"] is None
    assert view["proposed"] == {"start_us": 111_000_000, "end_us": 145_000_000}
    assert view["after"]["text"] == QUALIFICATION
    proposal = view["proposed"]
    extension = {"start_us": proposal["start_us"], "end_us": view["after"]["source"]["end_us"]}
    first_cue = view["captions"]["groups"][0]
    updated_text = first_cue["text"].upper()
    update = {**identity, "expected_revision": view["current_revision"], "interval": extension, "include_gameplay": True,
              "caption_text": {first_cue["id"]: updated_text},
              "caption_style": {**view["captions"]["style"], "position": "top", "size": 64}}

    def unexpected(*args, **kwargs):
        raise AssertionError("Captured review must not reacquire the source or run selection")

    monkeypatch.setattr(AssetService, "import_youtube", unexpected)
    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", unexpected)
    edited = client.post(review_path + "/sequence", json=update)
    assert edited.status_code == 200, edited.json()
    result = edited.json()
    sequence = result["sequence"]
    assert result["include_gameplay"] and sequence["arcade_loop"]
    assert result["proposed"] == proposal and sequence["reviewed_cut"]["source"] == extension
    assert sequence["captured_clip"]["source"] == proposal and sequence["audio"][0]["source"] == extension
    assert len(sequence["items"]) == 2
    assert result["captions"]["groups"][0]["text"] == updated_text and result["captions"]["style"]["position"] == "top"
    transcript = repo.get_speech_analysis(job.transcription_ids[0]).transcript
    displayed = {word["id"]: word["timeline"] for group in result["captions"]["groups"] for word in group["words"]}
    words = [word for word in transcript.words if extension["start_us"] <= word.source.start_us < extension["end_us"]]
    assert displayed == {word.id: {"start_us": word.source.start_us - extension["start_us"],
                                  "end_us": word.source.end_us - extension["start_us"]} for word in words}
    assert client.post(review_path + "/sequence", json=update).json() == result
    rejected = client.post(review_path + "/sequence", json={**update, "interval": proposal})
    assert rejected.status_code == 409 and rejected.json()["error"]["code"] == "revision_conflict"
    overflow = client.post(review_path + "/sequence", json={**update, "expected_revision": result["current_revision"],
        "caption_text": {first_cue["id"]: "W" * 1000}})
    assert overflow.status_code == 422 and repo.get_project(job.project_id).current_revision == result["current_revision"]

    framing_path = f"/api/v1/jobs/{job.id}/outputs/{first['asset_id']}/framing"
    framing = client.get(framing_path, params={"revision": job.revision, "cut_id": result["cut_id"]}).json()
    changed = client.post(framing_path, json={"revision": job.revision, "expected_revision": framing["current_revision"],
        "recipe_hash": framing["recipe_hash"], "cut_id": framing["cut_id"], "item_id": sequence["items"][-1]["id"],
        "override": {"mode": "fill"}, "save_id": new_id()})
    assert changed.status_code == 200, changed.json()
    corrected = changed.json()
    assert corrected["sequence"]["id"] == sequence["id"]
    assert corrected["sequence"]["items"][-1]["framing"] == "fill"
    assert corrected["sequence"]["audio"] == sequence["audio"] and corrected["sequence"]["captions"] == sequence["captions"]
    assert client.get(first["download_url"]).content == original and client.get(sibling["download_url"]).content == sibling_bytes
    other = client.get(review_path, params={**identity, "output_asset_id": sibling["asset_id"]}).json()
    assert other["sequence"] is None and other["include_gameplay"] is False

    options = f"/api/v1/jobs/{job.id}/outputs/{first['asset_id']}/options"
    sibling_options = options.replace(first["asset_id"], sibling["asset_id"])
    off = client.post(options, json={"expected_revision": corrected["edit_revision"], "include_captions": False})
    assert off.status_code == 200 and off.json()["state"] == "queued", off.text
    assert client.get(sibling_options).json()["media_asset_id"] == sibling["asset_id"]
    assert client.get(sibling_options).json()["include_captions"]
    muted = client.get(review_path, params=identity).json()
    assert not muted["include_captions"] and muted["captions"] is None
    assert muted["sequence"]["items"] == corrected["sequence"]["items"]
    assert muted["sequence"]["captions"] == corrected["sequence"]["captions"]
    assert client.post(options, json={"expected_revision": corrected["edit_revision"], "include_captions": True}).status_code == 409
    restored = client.post(options, json={"expected_revision": muted["current_revision"], "include_captions": True})
    assert restored.status_code == 200, restored.text
    assert restored.json()["state"] == "queued"  # The other edits still require their own export.
    assert client.get(review_path, params=identity).json()["captions"] == result["captions"]
    assert client.get(sibling["download_url"]).content == sibling_bytes
    independent = client.post(sibling_options, json={"expected_revision": corrected["edit_revision"], "include_captions": False})
    assert independent.status_code == 200 and not independent.json()["include_captions"], independent.text
    assert client.get(options).json()["include_captions"]

    with closing(Database(repo.store.root)) as db:
        reopened = Repository(db)
        persisted = reopened.get_revision(job.project_id, corrected["edit_revision"])
        assert persisted.snapshot.sequences[0].reviewed_cut.source.model_dump() == extension
        earlier = reopened.get_revision(job.project_id, result["current_revision"])
        assert earlier.snapshot.sequences[0].items[-1].framing == "manual"  # The added seconds continue the crop of the clip.
    created = client.post(f"/api/v1/projects/{job.project_id}/previews", json={"revision": corrected["edit_revision"],
        "sequence_id": sequence["id"], "mode": "exact"})
    assert created.status_code == 201, created.json()
    _, location = AssetService(repo).resolve(created.json()["asset_id"])
    media = validate_media(location, required=("video", "audio"))
    assert media.duration_us == 42_000_000 and len(speech.calls) == 1


@pytest.mark.parametrize(("planned", "captioned"), [(True, True), (False, True), (True, False)])
def test_new_jobs_use_big_captions_and_earlier_jobs_keep_the_classic_look(repo, wired, monkeypatch, planned, captioned):
    import main
    from app.domain.timeline import caption_style_for
    from app.worker.versions import workflow_versions

    client, source, speech = wired
    speech.body = wire(long_payload([(111, 118, QUESTION), (120, 145, LONG_ANSWER), (147, 153, QUALIFICATION)])).encode()
    monkeypatch.setenv("CLIPR_WHOLE_TRANSCRIPT_CLIPS", "true")
    monkeypatch.setenv("CLIPR_CLIP_SHOT_CROP", "false")  # A crop would leave no bar above the picture for captions.
    get_settings.cache_clear()
    monkeypatch.setattr(main, "settings", get_settings())
    if not planned:  # A job submitted before this look existed.
        monkeypatch.setattr("app.storage.job_service.workflow_versions", lambda *args: workflow_versions(*args, big_captions=False))
    monkeypatch.setattr("app.worker.dialogue_selection.generate_text", lambda contents, **kwargs: SimpleNamespace(
        text=wire([{**DETAILS, "setup": "L1", "anchor": "L2", "payoff": "L2"}])))
    submitted = saved_job(client, audience=BRIEF, min_duration_seconds=30, max_duration_seconds=50, max_clips=1, include_gameplay=False,
                          **({} if captioned else {"include_captions": False}))
    worker = Worker(repo)
    job = finish(worker, submitted["id"])
    assert job.state == "completed", job.errors
    assert ("caption_look" in worker.queue.plan_for(job.id).versions) == planned
    clip, = client.get(f"/status/{job.id}").json()["clips"]
    path, identity = f"/api/v1/jobs/{job.id}/clip-review", {"revision": job.revision, "output_asset_id": clip["asset_id"]}
    view = client.get(path, params=identity).json()
    if not captioned:  # Captions turned on later follow the job, too.
        assert view["captions"] is None
        added = client.post(path + "/sequence", json={**identity, "expected_revision": view["current_revision"],
            "interval": view["proposed"], "include_captions": True})
        assert added.status_code == 200, added.text
        captions = added.json()["captions"]
        assert captions["style"]["look"] == "big-yellow" and all(len(group["words"]) <= 4 for group in captions["groups"])
        return
    style = view["captions"]["style"]
    assert style.get("look", "classic") == ("big-yellow" if planned else "classic")

    def edit(**changes):
        current = client.get(path, params=identity).json()["current_revision"]
        response = client.post(path + "/sequence", json={**identity, "expected_revision": current,
            "interval": view["proposed"], **changes})
        assert response.status_code == 200, response.text
        return response.json()["captions"]

    # An unrelated edit keeps the look. Switching keeps every cue, its text and its timing.
    kept = edit(include_captions=True)
    assert kept["style"] == style and kept["groups"] == view["captions"]["groups"]
    other = "classic" if planned else "big-yellow"
    switched = edit(caption_look=other)
    assert switched["style"].get("look", "classic") == other and switched["groups"] == kept["groups"]
    restyled = edit(caption_style={**switched["style"], "position": "top", "color": "#00FF00"})
    assert restyled["style"].get("look", "classic") == other and restyled["style"]["color"] == "#00FF00"
    assert edit(caption_look=other)["style"] == restyled["style"]
    back = edit(caption_look=style.get("look", "classic"))
    assert back["style"].get("look", "classic") == style.get("look", "classic")
    if planned:
        # This fixture letterboxes the source, so the captions move onto the bar above the picture.
        assert back["style"] == {**caption_style_for("big-yellow").model_dump(), "position": "top", "margin_top": 318}
        options = f"/api/v1/jobs/{job.id}/outputs/{clip['asset_id']}/options"
        current = client.get(path, params=identity).json()["current_revision"]
        split = client.post(options, json={"expected_revision": current, "include_gameplay": True})
        assert split.status_code == 200, split.text
        assert client.get(path, params=identity).json()["captions"]["style"]["look"] == "big-yellow"
        export = client.post("/api/v1/jobs", json={"kind": "export", "project_id": job.project_id,
            "revision": client.get(path, params=identity).json()["current_revision"],
            "sequence_id": client.get(path, params=identity).json()["sequence"]["id"], "idempotency_key": "big-export"})
        assert export.status_code == 202, export.text
        done = finish(Worker(repo), export.json()["id"])
        assert done.state == "completed", done.errors
        sidecar = repo.asset_path(repo.get_export(done.export_ids[0]).caption_sidecars.ass)[1].read_text(encoding="utf-8")
        assert "\\fnAnton" in sidecar and "Style: Default,Bebas Neue" in sidecar

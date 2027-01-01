"""Links to Twitch and to Kick can each be switched off. What was made from them stays usable."""
import pytest

from app.core.settings import get_settings
from app.media import youtube
from app.media.assets import AssetStore
from app.storage.repository import StoreError
from test_imports import URL, api, environment, media
from test_kick_links import KICK
from test_part_jobs import CHOSEN, fail_transcription, imported, saved_draft, submitted
from test_twitch_links import TWITCH, server

SITES = [("twitch", "Twitch", TWITCH, KICK), ("kick", "Kick", KICK, TWITCH)]


@pytest.fixture
def switch(monkeypatch):
    def change(site, on):
        monkeypatch.setenv(f"CLIPR_{site.upper()}_LINKS", "true" if on else "false")
        get_settings.cache_clear()
    yield change
    get_settings.cache_clear()


def capabilities(server):
    return server.client.get("/api/v1/capabilities").json()


@pytest.mark.parametrize("site, name, link, other", SITES)
def test_a_site_that_is_off_starts_no_job_and_the_others_go_on(server, switch, site, name, link, other):
    assert "links_off" not in capabilities(server)  # An open page of an older version would not know the word.
    switch(site, False)
    assert capabilities(server)["links_off"] == [site]
    for url in (link, link + "#t=7200-14400"):
        refused = submitted(server, *saved_draft(server, url=url))
        assert (refused.status_code, refused.json()["error"]["code"]) == (409, "link_site_off")
        assert f"Links to {name} are switched off" in refused.json()["error"]["message"]
    assert not server.asked
    for url in (other, URL):
        assert submitted(server, *saved_draft(server, url=url)).status_code == 202
    switch(site, True)
    assert submitted(server, *saved_draft(server, url=link)).status_code == 202


@pytest.mark.parametrize("site, name, link, other", SITES)
def test_nothing_asks_a_site_that_is_off(environment, monkeypatch, switch, site, name, link, other):
    monkeypatch.setattr(youtube, "run_process", lambda *_, **__: pytest.fail("asked the site"))
    switch(site, False)
    with AssetStore().attempt() as attempt:
        for ask in (youtube.download_into, youtube.read_details):
            with pytest.raises(StoreError) as caught:
                ask(attempt, link)
            assert caught.value.code == "link_site_off"


def test_a_finished_download_stays_usable_after_its_site_was_switched_off(server, switch):
    project, revision = saved_draft(server, url=TWITCH, **CHOSEN)
    job = imported(server, project, revision)
    fail_transcription(server, job)
    switch("twitch", False)
    assert server.client.get(f"/api/v1/projects/{project}/draft").json()["draft"]["url"] == TWITCH
    assert server.client.get(f"/api/v1/jobs/{job}").status_code == 200
    again = imported(server, project, server.repo.get_job(job).revision, "again", source_job_id=job)
    assert server.worker.queue.results(again)["import"].data["source_asset_id"] and len(server.asked) == 1


def test_a_video_can_still_be_uploaded_for_a_link_whose_site_was_switched_off(server, media, switch, monkeypatch):
    def refused(*args, **kwargs):
        raise StoreError("import_timeout", "Too slow.", 408, stage="import")
    monkeypatch.setattr(youtube, "download_with_retry", refused)
    project, revision = saved_draft(server, url=TWITCH)
    job = submitted(server, project, revision).json()["id"]
    server.worker.run_once()
    assert server.repo.get_job(job).state == "failed"
    switch("twitch", False)
    upload = server.client.post(f"/api/v1/jobs/{job}/source-upload", content=(media / "landscape_audio.mp4").read_bytes(),
                                headers={"Content-Type": "application/octet-stream"})
    assert upload.status_code == 201
    again = submitted(server, project, server.repo.get_job(job).revision, key="again", source_job_id=job, replacement_asset_id=upload.json()["id"])
    assert again.status_code == 202

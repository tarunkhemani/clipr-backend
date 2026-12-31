"""The list of projects: named after their video, with the state of the newest job, and an archive."""
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings
from app.domain.base import new_id
from app.domain.records import Provenance
from app.storage import tables as t
from app.storage.asset_service import AssetService
from app.storage.draft_service import DraftService
from app.storage.project_summaries import project_summaries
from test_clip_posts import Shop
from test_drafts import URL, ClipDraft, save_request
from test_instagram_stuck import mp4s
from test_publishing_instagram_queue import owner, save_link
from test_publishing_queue import client_for, media_fixture, repo

OTHER = "https://www.youtube.com/watch?v=ZbCdEfGhI_2"


@pytest.fixture
def client(repo):
    with client_for(repo) as client:
        yield client


def project_with_job(client, repo, *, url=URL, name="Untitled clips", key="job", title=None, state=None):
    created = client.post("/api/v1/projects", json=dict(name=name, kind="clips")).json()
    DraftService(repo).save(created["id"], save_request(name=name, draft=ClipDraft(url=url)))
    job = client.post(f"/api/v1/projects/{created['id']}/creations", json=dict(expected_revision=2, idempotency_key=key)).json()["id"]
    if title:
        name_video(repo, job, title)
    return created["id"], job


def name_video(repo, job, title):
    with repo.engine.begin() as connection:
        connection.execute(t.job_queue.update().where(t.job_queue.c.job_id == job).values(
            results={"import": {"artifact_ids": [], "data": {"video": {"title": title}}}}))


def titles(client, **query):
    response = client.get("/api/v1/project-summaries", params=query)
    assert response.status_code == 200, response.text
    return {entry["id"]: entry["title"] for entry in response.json()}


def test_an_unnamed_project_shows_the_title_of_its_video_and_a_named_one_keeps_its_name(client, repo):
    first, job = project_with_job(client, repo)
    named, _ = project_with_job(client, repo, name="My favourite", key="named", title="A video title")
    legacy, _ = project_with_job(client, repo, name="Imported video clips", key="legacy", url=OTHER, title="Another video")
    before = client.get(f"/api/v1/projects/{first}").json()
    assert titles(client)[named] == "My favourite" and titles(client)[legacy] == "Another video"
    # The same link was downloaded before, so its title is known at once.
    assert titles(client)[first] == "A video title"
    name_video(repo, job, "T" * 150)
    assert titles(client)[first] == "T" * 119 + "…"
    assert client.get(f"/api/v1/project-summaries/{first}").json()["title"] == "T" * 119 + "…"
    # Nothing was saved, so an open draft is never disturbed and an older version still sees the old name.
    assert client.get(f"/api/v1/projects/{first}").json() == before


def test_a_new_video_does_not_keep_the_title_of_the_one_before(client, repo):
    project, _ = project_with_job(client, repo, title="First video")
    revision = repo.get_project(project).current_revision
    DraftService(repo).save(project, save_request(revision, name="Untitled clips", draft=ClipDraft(url=OTHER)))
    response = client.post(f"/api/v1/projects/{project}/creations", json=dict(expected_revision=revision + 1, idempotency_key="second"))
    assert response.status_code == 202, response.text
    entry, = client.get("/api/v1/project-summaries").json()
    assert (entry["title"], entry["video_url"], entry["job_state"]) == ("Untitled clips", OTHER, "queued")


def test_names_can_stay_as_they_are(client, repo, monkeypatch):
    project, _ = project_with_job(client, repo, title="A video title")
    monkeypatch.setenv("CLIPR_NAME_PROJECTS_AFTER_VIDEO", "false")
    get_settings.cache_clear()
    assert titles(client)[project] == "Untitled clips"


def test_the_newest_job_gives_the_state_and_projects_nobody_used_are_left_out(client, repo):
    empty = client.post("/api/v1/projects", json=dict(name="Untitled clips", kind="clips")).json()["id"]
    kept = client.post("/api/v1/projects", json=dict(name="Ideas", kind="story")).json()["id"]
    typed = client.post("/api/v1/projects", json=dict(name="Untitled clips", kind="clips")).json()["id"]
    DraftService(repo).save(typed, save_request(name="Untitled clips", draft=ClipDraft(url=OTHER)))
    working, _ = project_with_job(client, repo)
    entries = {entry["id"]: entry for entry in client.get("/api/v1/project-summaries").json()}
    assert empty not in entries and set(entries) == {kept, typed, working}
    assert entries[working]["job_state"] == "queued" and entries[kept]["job_state"] is None
    assert entries[typed]["title"] == "Untitled clips" and entries[typed]["video_url"] == OTHER
    assert len(client.get("/api/v1/project-summaries", params=dict(limit=2)).json()) == 2
    assert client.get(f"/api/v1/project-summaries/{empty}").json()["title"] == "Untitled clips"


def test_an_uploaded_video_gives_its_file_name(repo, owner, mp4s):
    shop = Shop(repo, *owner, mp4s)
    asset, path = media_fixture(repo, b"named", provenance=Provenance(origin="upload", original_name="Street food, Delhi.mp4"))
    repo.register_asset(asset, path)
    project, job, _ = shop.job([(10, 40), (50, 80)])
    with repo.engine.begin() as connection:
        connection.execute(sa.text("UPDATE projects SET record=json_set(record,'$.name','Untitled clips') WHERE id=:id"), dict(id=project))
        payload = connection.scalar(sa.select(t.job_queue.c.payload).where(t.job_queue.c.job_id == job))
        payload["parameters"] = {**payload["parameters"], "source_asset_id": asset.id}
        connection.execute(t.job_queue.update().where(t.job_queue.c.job_id == job).values(payload=payload))
    entry = project_summaries(repo, project_id=project)[0]
    assert (entry.title, entry.job_state, entry.clips) == ("Street food, Delhi", "completed", 2)


def archive(client, project, archived=True):
    revision = client.get(f"/api/v1/projects/{project}").json()["current_revision"]
    return client.patch(f"/api/v1/projects/{project}", json=dict(expected_revision=revision, archived=archived))


def test_an_archived_project_leaves_the_list_and_can_come_back(client, repo):
    project, job = project_with_job(client, repo, title="A video title")
    assert archive(client, project).status_code == 200
    assert titles(client) == {} and titles(client, archived=True) == {project: "A video title"}
    assert client.get(f"/api/v1/jobs/{job}").json()["state"] == "queued"  # Nothing is stopped or deleted.
    assert client.get(f"/api/v1/projects/{project}/draft").json()["draft"]["url"] == URL
    assert archive(client, project, False).status_code == 200
    assert titles(client) == {project: "A video title"} and titles(client, archived=True) == {}


def test_a_project_whose_file_is_gone_can_still_be_named_and_archived(repo, owner, mp4s):
    shop = Shop(repo, *owner, mp4s)
    project, _, _ = shop.job([(10, 40)])
    repo.save(project, repo.get_project(project).current_revision, add_asset=shop.source)
    AssetService(repo).resolve(shop.source)[1].unlink()
    draft = shop.client.get(f"/api/v1/projects/{project}/draft").json()
    response = shop.client.put(f"/api/v1/projects/{project}/draft", json=dict(expected_revision=draft["project"]["current_revision"],
        save_id=new_id(), name="My stream", draft=draft["draft"]))
    assert response.status_code == 200, response.text
    response = archive(shop.client, project)
    assert response.status_code == 200 and response.json()["name"] == "My stream", response.text
    assert archive(shop.client, project, False).status_code == 200


def test_a_clip_in_the_instagram_queue_is_posted_although_its_project_is_archived(repo, owner, mp4s):
    shop = Shop(repo, *owner, mp4s)
    auto, _, _ = shop.job([(10, 40)], auto=True, key="auto")
    project, job, clips = shop.job([(300, 330)], key="own")
    assert shop.post(job, clips[0]).status_code == 202
    assert archive(shop.client, project).status_code == archive(shop.client, auto).status_code == 200
    waiting = len(shop.overview())
    shop.work()
    shop.run(80)
    assert waiting == 2 and len(shop.overview()) == 2 and len(shop.instagram.posts) == 2

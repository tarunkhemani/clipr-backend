"""Publishing may use a declared upload. A link is only a lookup key: two parts of one video are two sources."""
from urllib.parse import parse_qs, urlsplit

import sqlalchemy as sa

from app.domain.base import utc_now
from app.domain.publishing import OriginalIdentity
from app.domain.youtube import linked_part, linked_video, part_link, streaming_site
from app.media.video_parts import check_part_upload
from app.media.youtube import canonical_video_url, clip_link
from app.storage.asset_service import AssetService
from app.storage.repository import StoreError
from app.storage.resource_service import time_us
from app.storage.tables import publishing_originals as originals


def source_link(url, start=None, end=None):
    """The one address of a link to publish from, with the part that it or the draft names."""
    try:
        video = linked_video(url)
        values = parse_qs(urlsplit(url.strip()).query, keep_blank_values=True).get("v")
        if video.site == "youtube" and values is not None and values != [video.id]:
            raise ValueError()
    except ValueError:
        if streaming_site(url):
            canonical_video_url(url)  # Says which links of that site work.
        raise StoreError("publishing_link_invalid", "Use a link to one YouTube video or one recorded Twitch or Kick stream.") from None
    return clip_link({"url": url, "part_start_seconds": start, "part_end_seconds": end})


def draft_link(draft):
    return source_link(draft.url, draft.part_start_seconds, draft.part_end_seconds)


def source_key(link):
    """What an original is saved under. For a whole YouTube video it is the plain ID, as it always was."""
    return part_link(linked_video(link).key, linked_part(link))


def conflict():
    return StoreError("publishing_original_conflict", "Check the original, video identity and owner declaration.", 409)


def attach_original(repository, owner_id, asset_id, *, rights_confirmed, url=None):
    if not owner_id or rights_confirmed is not True:
        raise StoreError("publishing_rights_required", "Confirm your authority to publish the original.", 403)
    link = source_link(url) if url is not None else None
    video_id = source_key(link) if link else None
    asset = validate_upload(repository, asset_id, link)
    with repository.engine.begin() as connection:
        connection.exec_driver_sql("BEGIN IMMEDIATE")
        save_original(connection, owner_id, asset, video_id)
    return {"asset_id": asset_id, "video_id": video_id}


def validate_upload(repository, asset_id, link):
    asset, _ = AssetService(repository).resolve(asset_id)
    provenance = asset.provenance
    made_for = provenance.source_identity
    if (provenance.origin != "upload" or asset.metadata.kind != "video" or provenance.provider
            or provenance.parent_asset_ids
            or (made_for and (link is None or source_key(source_link(made_for)) != source_key(link)))):
        raise conflict()
    if link and (part := linked_part(link)):
        check_part_upload(asset.metadata.duration_us, part)
    return asset


def save_original(connection, owner_id, asset, video_id):
    match = (originals.c.asset_id == asset.id) | (
        (originals.c.sha256 == asset.sha256) & (originals.c.owner_id != owner_id))
    if video_id:
        match |= originals.c.video_id == video_id
    existing = connection.execute(sa.select(originals).where(match)).all()
    if existing:
        row = existing[0]
        if len(existing) != 1 or (row.owner_id, row.asset_id, row.video_id, row.sha256) != (
                owner_id, asset.id, video_id, asset.sha256):
            raise conflict()
        return original_identity(row)
    authorized_us = time_us(utc_now())
    connection.execute(originals.insert().values(owner_id=owner_id, asset_id=asset.id,
        video_id=video_id, sha256=asset.sha256, authorized_us=authorized_us))
    return OriginalIdentity(asset_id=asset.id, sha256=asset.sha256, authorized_us=authorized_us)


def original_identity(row):
    return OriginalIdentity(asset_id=row.asset_id, sha256=row.sha256, authorized_us=row.authorized_us)


def declared_original(connection, owner_id, video_id):
    return connection.execute(sa.select(originals).where(originals.c.owner_id == owner_id,
        originals.c.video_id == video_id)).one_or_none()


def withdraw_original(connection, owner_id, asset_id):
    if not connection.execute(originals.delete().where(
            originals.c.owner_id == owner_id, originals.c.asset_id == asset_id)).rowcount:
        raise StoreError("publishing_original_required", "No original declaration was found.", 404)


def original_for(repository, owner_id, draft):
    if not owner_id:
        raise StoreError("publishing_owner_required", "Sign in as the publishing owner.", 403)
    key = source_key(draft_link(draft)) if draft.url or not draft.source_asset_id else None
    match = originals.c.asset_id == draft.source_asset_id if draft.source_asset_id else originals.c.video_id == key
    with repository.engine.connect() as connection:
        row = connection.execute(sa.select(originals).where(match, originals.c.owner_id == owner_id)).one_or_none()
    if row is None:
        raise StoreError("publishing_original_required", "Attach an authorized original before publishing.", 409)
    if key and key != row.video_id:
        raise conflict()
    return row


def verify_original(connection, binding, source):
    # Recheck under the submission writer after resolving and hashing the file.
    if (source.id != binding.asset_id or source.sha256 != binding.sha256 or
            connection.execute(sa.select(originals).where(originals.c.asset_id == source.id)).one_or_none() != binding):
        raise conflict()

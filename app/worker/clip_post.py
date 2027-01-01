"""Make the copy of a finished clip that goes to Instagram, YouTube or both. The owner has seen the clip, so its picture and sound stay."""
from fractions import Fraction

from app.domain.base import Rational
from app.domain.export import NEW_CLIP_ENCODING, ExportSpec
from app.media.errors import MediaError
from app.media.export import render_source
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.media.render_capture import capture_renders
from app.media.versions import reel_export_enabled, reel_mark
from app.publisher.reel_media import suitable
from app.storage.asset_service import AssetService
from app.worker.contracts import StageOutput


def own_mark(source, sequence):
    """Keep the credit of stock gameplay, and tell this copy from an earlier one of the same clip."""
    found = run_process([binary("ffprobe"), "-v", "error", "-show_entries", "format_tags=comment",
                         "-of", "default=nw=1:nk=1", str(source)]).stdout.strip()
    return f"{found} Clipr post {sequence}".strip()


def make_copy(context):
    from app.worker.workflows import publish_creation

    post = context.claim.plan.parameters["post_clip"]
    asset, source = AssetService(context.repository).resolve(post["asset_id"])
    if asset.sha256 != post["sha256"]:
        raise MediaError("asset_changed", "The clip changed after you approved it. Post it again from the results.", stage="render")
    media = probe_media(source, required=("video", "audio"))
    rate, sound = Fraction(media.video.frame_rate), media.audio
    # The measured length is rounded to a microsecond. Rounded up, it would ask for one more picture than the clip has.
    pictures = round(Fraction(media.video.duration_us or media.duration_us, 1_000_000) * rate)
    spec = ExportSpec(width=media.video.width, height=media.video.height, duration_us=int(pictures * 1_000_000 / rate),
        frame_rate=Rational(numerator=rate.numerator, denominator=rate.denominator),
        sample_rate=44100 if sound.sample_rate == 44100 else 48000, channels=1 if sound.channels == 1 else 2, **NEW_CLIP_ENCODING)
    store, number = context.repository.store, post["clip_number"]
    folder = store.check(store.root / "clips" / context.claim.attempt_id)
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / f"{context.claim.job.id}_clip{number}.mp4"
    reel, mark = reel_export_enabled.set(True), reel_mark.set(own_mark(source, post["sequence"]))
    try:
        with capture_renders(clip_validation=True):
            render_source(str(source), str(path), spec)
            # Posts that an older version queued go to Instagram only and do not say so.
            platforms = post.get("platforms", ["instagram"])
            refused = "instagram" in platforms and suitable(path, path.read_bytes()) is None
            if refused and platforms == ["instagram"]:
                raise MediaError("reel_not_accepted", "Instagram does not accept a clip like this.", stage="render")
            card = {"clip_number": number, "title": post["title"], "selection_method": "owner_post",
                    "duration": spec.duration_us / 1_000_000, "download_url": f"/download/clip/{context.claim.job.id}/{number}"}
            if refused:
                card["refused_by"] = "instagram"  # The Short still goes out.
            copy = publish_creation(context, path, "clip", number, card)
    finally:
        reel_mark.reset(mark)
        reel_export_enabled.reset(reel)
    return StageOutput(artifact_ids=[copy.id], data={"clips": [{**card, "asset_id": copy.id}], "failures": []})

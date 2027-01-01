"""Can this computer download a part of a video from each site?  python -B -m tools.check_downloads [LINK#t=START-END ...]

Takes one minute each from YouTube, Twitch and Kick, in the same way as a job, and deletes it again. It needs no database, no
ChatGPT and no Groq, and starts no job. Meant for a server, which a site may treat differently from a PC at home.
YouTube's cookies are used when CLIPR_COOKIE_FILE names them, and never for another site.
Recordings disappear, those of Kick after about 30 days. Then give other links, with the times in seconds.
"""
import json
import sys
import time

from app.core.settings import get_settings, initialize_storage
from app.domain.youtube import linked_part, linked_video
from app.media import youtube
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.probe import probe_media

LINKS = ("https://www.youtube.com/watch?v=ut729170L0M#t=7200-7260",
         "https://www.twitch.tv/videos/2972529799#t=7200-7260",
         "https://kick.com/destiny/videos/01a27b6b-66f0-7ab5-abe8-9b3ec06c2934#t=10800-10860")


def browser_imitation():
    """Whether yt-dlp can imitate a browser, which Kick asks for."""
    from yt_dlp import YoutubeDL
    from yt_dlp.networking.impersonate import ImpersonateTarget
    with YoutubeDL({"quiet": True}) as ydl:
        return ydl._impersonate_target_available(ImpersonateTarget())


def check(link):
    video, part = linked_video(link), linked_part(link)
    found = {"site": video.name, "link": link}
    began = time.monotonic()
    try:
        if part is None:
            raise MediaError("part_missing", "Name a part, such as #t=60-120 after the link.", stage="import")
        with AssetStore().attempt() as attempt:
            path, info, _ = youtube.download_into(attempt, video.url, part=part, pieces=youtube.pieces_at_once(video.site))
            file = probe_media(path)
            found.update(ok=True, title=info.get("title"), part=info["part"], megabytes=round(path.stat().st_size / 1e6, 1),
                         height=file.video and file.video.height, sound=file.audio is not None)
    except MediaError as error:
        found.update(ok=False, code=error.code, message=str(error), status=getattr(error, "status_code", None))
    return {**found, "seconds": round(time.monotonic() - began, 1)}


def main(links=()):
    settings = get_settings()
    initialize_storage(settings)
    print(json.dumps({"browser_imitation": browser_imitation(), "youtube_cookies": bool(settings.cookie_file)}), flush=True)
    results = []
    for link in links or LINKS:
        results.append(check(link))
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    return 0 if all(result["ok"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

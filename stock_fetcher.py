import re
import requests
import time
from app.core.settings import get_settings
from app.providers.usage import request_with_retry
from app.providers.retry import ProviderError
from app.providers.http import response_file, response_json, transport_timeout
from app.storage.repository import StoreError

COMMON_WORDS = {"the", "and", "with", "for", "from", "that", "this", "into", "over", "his", "her", "its", "their",
                "video", "footage", "shot", "scene", "close", "view", "background"}


def search_pexels(query: str, per_page: int = 5) -> list:
    """Search Pexels for videos. Returns list of video URLs."""
    key = get_settings().pexels_api_key
    if not key:
        return []
    try:
        def search(receipt):
            started = time.monotonic()
            with requests.get(
                "https://api.pexels.com/videos/search",
                headers={"Authorization": key},
                params={"query": query, "per_page": per_page,
                        "orientation": "portrait", "size": "medium"},
                stream=True, timeout=transport_timeout(10),
            ) as resp:
                receipt.status(resp.status_code)
                resp.raise_for_status()
                return response_json(resp, started=started)
        body = request_with_retry(search, "pexels", "video-search", stage="scene_assets",
            requested_input_units=len(query), input_unit="characters")

        videos = body.get("videos", [])
        results = []
        for v in videos:
            # Get best quality video file
            files = sorted(v.get("video_files", []),
                          key=lambda f: f.get("width", 0), reverse=True)
            for f in files:
                if f.get("width", 0) >= 720:
                    results.append({
                        "url":      f["link"],
                        "duration": v.get("duration", 10),
                        "source":   "pexels",
                        "query":    query,
                        "about":    page_words(v.get("url")),
                    })
                    break

        return results
    except (StoreError, ProviderError):
        raise
    except Exception as e:
        from app.core.observability import log_event
        log_event("stock_search_failed", provider="pexels", cause=type(e).__name__, outcome="failed")
        return []


def search_pixabay(query: str, per_page: int = 5) -> list:
    """Search Pixabay for videos. Returns list of video URLs."""
    key = get_settings().pixabay_api_key
    if not key:
        return []
    try:
        def search(receipt):
            started = time.monotonic()
            with requests.get(
                "https://pixabay.com/api/videos/",
                params={
                    "key":        key,
                    "q":          query,
                    "per_page":   per_page,
                    "video_type": "film",
                    "order":      "popular",
                },
                stream=True, timeout=transport_timeout(10),
            ) as resp:
                receipt.status(resp.status_code)
                resp.raise_for_status()
                return response_json(resp, started=started)
        body = request_with_retry(search, "pixabay", "video-search", stage="scene_assets",
            requested_input_units=len(query), input_unit="characters")

        hits    = body.get("hits", [])
        results = []
        for h in hits:
            videos  = h.get("videos", {})
            # Prefer large or medium quality
            for quality in ["large", "medium", "small"]:
                if quality in videos and videos[quality].get("url"):
                    results.append({
                        "url":      videos[quality]["url"],
                        "duration": h.get("duration", 10),
                        "source":   "pixabay",
                        "query":    query,
                        "about":    h.get("tags") or "",
                    })
                    break

        return results
    except (StoreError, ProviderError):
        raise
    except Exception as e:
        from app.core.observability import log_event
        log_event("stock_search_failed", provider="pixabay", cause=type(e).__name__, outcome="failed")
        return []


def page_words(url):
    """Pexels describes a video only in its address: /video/a-red-fox-in-snow-12345/"""
    match = re.search(r"/video/([^/?]+)", url or "")
    return re.sub(r"-?\d+$", "", match[1]).replace("-", " ") if match else ""


def subject_words(text):
    """The words of a text that name something, with a plain plural counted as the singular."""
    words = re.findall(r"[^\W_]+", text.lower())
    return {word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
            for word in words if len(word) > 2 and word not in COMMON_WORDS}


def score_result(result: dict, scene: dict) -> float:
    """How well a video fits a scene. The subject decides, and its length only between equal ones."""
    queries = scene.get("search_queries") or [result["query"]]
    about = subject_words(result.get("about", ""))

    def share(wanted):
        return len(wanted & about) / len(wanted) if wanted else 0.0
    # Searches are written from exact to broad, so an earlier one says more about an undescribed video.
    exactness = 1 - queries.index(result["query"]) / len(queries) if result["query"] in queries else 0
    long_enough = result.get("duration", 0) >= scene.get("duration", 5)
    return (3 * share(subject_words(queries[0])) + 2 * share(subject_words(scene.get("visual_description", "")))
            + exactness + .25 * long_enough)


def download_video(url: str, output_path: str) -> bool:
    from app.media.assets import staged_output
    try:
        def download(receipt):
            with staged_output(output_path) as temporary:
                started = time.monotonic()
                with requests.get(url, stream=True, timeout=transport_timeout(30)) as response:
                    receipt.status(response.status_code)
                    response.raise_for_status()
                    response_file(response, temporary, maximum=get_settings().import_max_bytes or float("inf"), started=started, seconds=30)
            return True
        return request_with_retry(download, "stock-download", "media", stage="scene_assets")
    except (StoreError, ProviderError):
        raise
    except Exception as error:
        from app.core.observability import log_event
        log_event("stock_download_failed", cause=type(error).__name__, outcome="failed")
        return False


def fetch_best_video_for_scene(
    scene:      dict,
    output_path: str,
) -> bool:
    """
    Tries all search queries across both sources.
    Downloads the best matching video.
    Returns True if successful.
    """
    queries   = scene.get("search_queries", ["nature"])
    all_results = []

    # Search all queries across both sources
    for query in queries:
        pexels_results  = search_pexels(query, per_page=3)
        pixabay_results = search_pixabay(query, per_page=3)
        all_results.extend(pexels_results + pixabay_results)

    if not all_results:
        from app.core.observability import log_event
        log_event("stock_search_empty")
        return False

    # Score and sort results
    for r in all_results:
        r["score"] = score_result(r, scene)

    all_results.sort(key=lambda x: x["score"], reverse=True)

    # Try downloading top results
    for result in all_results[:5]:
        from app.core.observability import log_event
        log_event("stock_download_started", provider=result["source"])
        if download_video(result["url"], output_path):
            log_event("stock_download_completed", provider=result["source"])
            return True

    return False

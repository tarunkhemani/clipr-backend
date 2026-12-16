import os
import requests
import subprocess
import random
import time
from app.core.settings import get_settings
from app.providers.usage import request_with_retry
from app.providers.retry import ProviderError
from app.providers.http import response_file, response_json, transport_timeout
from app.storage.repository import StoreError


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
                    })
                    break

        return results
    except (StoreError, ProviderError):
        raise
    except Exception as e:
        from app.core.observability import log_event
        log_event("stock_search_failed", provider="pixabay", cause=type(e).__name__, outcome="failed")
        return []


def score_result(result: dict, query: str, visual_description: str) -> float:
    """
    Scores a video result for relevance.
    Simple but effective: checks keyword overlap.
    """
    score = 0.0
    query_words = set(query.lower().split())
    desc_words  = set(visual_description.lower().split())
    source_url  = result.get("url", "").lower()

    # Longer videos score higher (more flexibility for trimming)
    duration = result.get("duration", 0)
    if duration >= 10:
        score += 2.0
    elif duration >= 5:
        score += 1.0

    return score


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
    visual    = scene.get("visual_description", "")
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
        r["score"] = score_result(r, queries[0], visual)

    all_results.sort(key=lambda x: x["score"], reverse=True)

    # Try downloading top results
    for result in all_results[:5]:
        from app.core.observability import log_event
        log_event("stock_download_started", provider=result["source"])
        if download_video(result["url"], output_path):
            log_event("stock_download_completed", provider=result["source"])
            return True

    return False

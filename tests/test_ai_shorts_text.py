"""AI Shorts keep every word of the script and look for stock video that shows the subject."""
import pytest

import stock_fetcher
from script_generator import clean_script


@pytest.mark.parametrize("raw, spoken", [
    ("Do **not** trust it.", "Do not trust it."),
    ("This is *really* odd, and ***very*** old.", "This is really odd, and very old."),
    ("# My title\nWe are #1 in town.\nCome in.", "We are #1 in town.\nCome in."),
    ("Join the #MeToo march.\n#fyp #viral", "Join the MeToo march."),
    ("Five * three is what the f*** he said.", "Five * three is what the f*** he said."),
    ("Narration: Hello. [music] Bye. (softly)", "Hello.  Bye."),
    ("**Hook:** Stop.\n* One\n* Two", "Hook: Stop.\nOne\nTwo"),
])
def test_a_script_loses_its_marks_and_no_words(raw, spoken):
    assert clean_script(raw) == spoken


def result(name, duration, query, **about):
    return {"url": f"https://files.example/{name}.mp4", "duration": duration, "source": "pexels", "query": query, **about}


def chosen(monkeypatch, found, scene):
    monkeypatch.setattr(stock_fetcher, "search_pexels", lambda query, per_page: [r for r in found if r["query"] == query])
    monkeypatch.setattr(stock_fetcher, "search_pixabay", lambda query, per_page: [])
    downloads = []
    monkeypatch.setattr(stock_fetcher, "download_video", lambda url, path: downloads.append(url) or True)
    assert stock_fetcher.fetch_best_video_for_scene(scene, "out.mp4")
    return downloads[0]


def test_stock_video_of_the_subject_wins_over_a_longer_one(monkeypatch):
    scene = {"search_queries": ["old lighthouse storm"], "visual_description": "A lighthouse in heavy waves", "duration": 6}
    found = [result("office", 30, "old lighthouse storm", about="people working in an office"),
             result("tower", 7, "old lighthouse storm", about="waves crash against lighthouses during storm")]
    assert chosen(monkeypatch, found, scene).endswith("tower.mp4")


def test_without_a_description_the_most_exact_search_and_its_own_order_decide(monkeypatch):
    scene = {"search_queries": ["red fox snow", "fox", "nature"], "visual_description": "A red fox in snow", "duration": 4}
    found = [result("trees", 60, "nature"), result("first", 6, "red fox snow"), result("second", 40, "red fox snow")]
    assert chosen(monkeypatch, found, scene).endswith("first.mp4")


def test_a_video_shorter_than_the_scene_comes_after_an_equal_one(monkeypatch):
    scene = {"search_queries": ["city night"], "visual_description": "City at night", "duration": 9}
    found = [result("short", 4, "city night", about="city night"), result("long", 12, "city night", about="city night")]
    assert chosen(monkeypatch, found, scene).endswith("long.mp4")


def test_what_the_services_say_about_a_video_is_kept(monkeypatch):
    answers = {"pexels": {"videos": [{"url": "https://www.pexels.com/video/a-red-fox-in-snow-12345/", "duration": 8,
                                      "video_files": [{"width": 1080, "link": "https://files.example/fox.mp4"}]}]},
               "pixabay": {"hits": [{"tags": "fox, snow, winter", "duration": 9, "videos": {"large": {"url": "https://files.example/b.mp4"}}}]}}
    monkeypatch.setattr(stock_fetcher, "request_with_retry", lambda operation, provider, *a, **k: answers[provider])
    monkeypatch.setattr(stock_fetcher, "get_settings", lambda: type("S", (), {"pexels_api_key": "x", "pixabay_api_key": "x"}))
    assert stock_fetcher.search_pexels("fox")[0]["about"] == "a red fox in snow"
    assert stock_fetcher.search_pixabay("fox")[0]["about"] == "fox, snow, winter"

"""Every moment found in a recording is compared, and one unusable choice costs only itself."""
from dataclasses import replace
import threading

import pytest

from app.core.settings import get_settings
from app.domain.dialogue import DialogueOptions
from app.domain.dialogue_discovery import LENGTHENED_CUT_VERSION, build_style_cuts, wire
from app.media.errors import MediaError
from app.providers.retry import ProviderError
from app.storage.asset_service import AssetService
from app.worker.workflows import style_render_candidates, style_summary
from test_fan_viewer import events
from test_clip_evidence import fixture_path
from test_comment_evidence import ADAPTER, comment, fixture_data
from test_dialogue_discovery import URL, long_payload, long_source, wired
from test_replay_metadata import frozen_youtube, import_youtube
from test_moment_look import look_job
from test_style_cuts import proposed, timed_dialogue
from test_style_delivery import enabled, saved_context
from test_style_selection import payload, scan_job
from test_worker import finish, repo


WORDS = ("anchor bridge candle desert engine forest guitar harbor island jungle kettle ladder magnet needle orange "
         "pepper quartz ribbon saddle tunnel umbrella violin walnut yellow").split()
MOMENTS = [f"The {word} story took nine whole seconds to tell." for word in WORDS]
BEST = MOMENTS[7]  # The last moment of a part, so taking turns between the parts never reached it.
TALK = [(4 + 15 * index, 13 + 15 * index, text) for index, text in enumerate(MOMENTS)]


def kind_of(request):
    if "original_request" in request:
        return "repair"
    if "lines" in request:
        return "discovery"
    if "neighborhoods" in request:
        return "evidence"
    if "count" in request:
        return "shortlist"
    if "max_choices" in request:
        return "rank"
    return "viewer" if "audience" in request else "fidelity"


def reviewer(kinds=None, *, order=(BEST,), **changes):
    """Answer each kind of request sensibly. `changes` replaces the answer to one kind."""
    def respond(contents, manifest):
        request = payload(contents)
        kind = kind_of(request)
        if kinds is not None:
            kinds.append(kind)
        if kind in changes:
            return changes[kind](request, manifest)
        if kind == "discovery":
            focus = range(request["focus"][0], request["focus"][1] + 1)
            return wire([{"setup": line[0], "anchor": line[0], "payoff": line[0], "quote": line[-1], "reason": "A story.",
                          "needs_media": False} for line in request["lines"] if line[0] in focus][:8])
        if kind == "viewer":
            return wire([{"cut_id": cut["cut_id"], "takeaway": cut["text"], "opening_promise": None, "payoff_quote": cut["text"],
                          "guesses": []} for cut in request["cuts"]])
        if kind == "fidelity":
            return wire([{"cut_id": cut["cut_id"], "verdict": "faithful", "reason": "It keeps the meaning.",
                          "evidence_refs": [cut["cut"][-1]["ref"]]} for cut in request["cuts"]])
        cuts = sorted(request["cuts"], key=lambda cut: next((place for place, text in enumerate(order) if text in cut["text"]), 99))
        if kind == "shortlist":
            return wire([cut["cut_id"] for cut in cuts[:request["count"]]])
        return wire([ranked(cut) for cut in cuts[:request["max_choices"]]])
    return respond


def ranked(cut, **changes):
    word = next(word for word in WORDS if word in cut["text"])
    return {"cut_id": cut["cut_id"], "title": f"Nine seconds about the {word}", "evidence_quote": cut["text"], "reason": "It lands.",
            **changes}


@pytest.fixture
def talk_job(scan_job, repo):
    """Choose the moments of a talk. The saved result has to pass the check of the render step, which is left out here."""
    def setup(respond, *, render=False, **options):
        options = {"max_clips": 3, "focus_bytes": 430, "speech_lines": TALK, "style_review": True, **options}
        worker, job_id, calls = scan_job(respond, **options)
        assert finish(worker, job_id) if render else worker.run_once()
        results = worker.queue.results(job_id)
        data = results["selection"].data if "selection" in results else {}
        if data.get("candidates"):
            source = repo.get_asset(results["import"].data["source_asset_id"])
            analysis = repo.get_speech_analysis(results["transcription"].data["analysis_id"])
            assert style_render_candidates(saved_context(worker, job_id), data, source, analysis) == data["candidates"]
        return worker, repo.get_job(job_id), data, calls
    return setup


def texts(data):
    return [candidate["hook"] for candidate in data["candidates"]]


def test_the_best_moment_wins_wherever_it_is_found(talk_job):
    kinds = []
    worker, job, data, calls = talk_job(reviewer(kinds))
    assert len(data["cut_construction"]["cuts"]) == len(MOMENTS)
    assert texts(data)[0] == BEST and len(data["candidates"]) == 3
    report = data["style_review"]
    assert report["complete"] and "selection_warning" not in data
    assert report["compared"] == style_summary(worker.queue.plan_for(job.id), worker.queue.results(job.id)["selection"], True,
                                               None)["compared_cuts"] == len(MOMENTS)
    # Only the winners and their spares are checked, and each kind takes one request.
    assert kinds == ["discovery"] * 4 + ["shortlist", "rank", "viewer", "fidelity"]
    assert len(report["reviews"]) == 6


def test_moments_that_lost_the_comparison_are_not_unfinished_work(talk_job):
    _, job, data, _ = talk_job(reviewer())
    assert data["candidates"] and "selection_warning" not in data


@pytest.mark.parametrize("spoil", [
    lambda text: text.replace("seconds", "secnods"),
    lambda text: "Something nobody said at all.",
    lambda text: None,
], ids=["one-wrong-letter", "invented", "missing"])
def test_one_wrong_quote_costs_one_clip(talk_job, spoil):
    kinds = []

    def rank(request, _):
        cuts = sorted(request["cuts"], key=lambda cut: cut["text"] != BEST)
        return wire([ranked(cuts[0]), ranked(cuts[1], evidence_quote=spoil(cuts[1]["text"])),
                     ranked(cuts[2], evidence_quote=cuts[2]["text"].rstrip(".") + "!"), ranked(cuts[3])])

    _, job, data, _ = talk_job(reviewer(kinds, rank=rank))
    assert kinds.count("rank") == 1 and "repair" not in kinds
    assert texts(data)[0] == BEST and len(data["candidates"]) == 3
    assert {candidate["selection_method"] for candidate in data["candidates"]} == {"reviewed"}
    # What the card quotes is always the wording of the transcript.
    assert all(item["evidence_quote"] in MOMENTS for item in data["style_review"]["ranked"])


def test_a_long_recording_is_read_to_the_end_and_still_reviewed(talk_job):
    kinds = []
    _, job, data, _ = talk_job(reviewer(kinds), focus_bytes=60, job_max_provider_calls=60)
    assert kinds.count("discovery") == len(data["discovery"]["batches"]) > 12
    assert data["discovery"]["complete"] and data["style_review"]["complete"]
    assert texts(data)[0] == BEST


def test_a_rejected_winner_is_replaced_by_the_next_best(talk_job):
    def fidelity(request, _):
        return wire([{"cut_id": cut["cut_id"], "verdict": "drop" if BEST in wire(cut["cut"]) else "faithful",
                      "reason": "Checked.", "evidence_refs": [cut["cut"][-1]["ref"]]} for cut in request["cuts"]])

    _, job, data, _ = talk_job(reviewer(fidelity=fidelity))
    assert BEST not in texts(data) and len(data["candidates"]) == 3
    assert [candidate["recommendation"]["rank"] for candidate in data["candidates"]] == [1, 2, 3]


def viewers(request, guesses):
    return [{"cut_id": cut["cut_id"], "takeaway": cut["text"], "opening_promise": None, "payoff_quote": cut["text"],
             "guesses": guesses} for cut in request["cuts"]]


@pytest.mark.parametrize(("guesses", "shown"), [
    ([{"item": "Khalil Drago", "reason": "The name is unclear."}], ["Khalil Drago: The name is unclear."]),
    ([{"text": "zero points", "reason": "Not explained."}, "Who she is"], ["zero points: Not explained.", "Who she is"]),
], ids=["item", "text-and-plain"])
def test_guesses_in_another_layout_cost_no_clip(talk_job, guesses, shown):
    # On January 2, 2027 seven of eight ranked clips were dropped because their guesses were objects.
    kinds = []
    _, job, data, _ = talk_job(reviewer(kinds, viewer=lambda request, _: wire(viewers(request, guesses))))
    assert "repair" not in kinds and data["style_review"]["complete"] and len(data["candidates"]) == 3
    assert all(candidate["recommendation"]["uncertainty"] == shown for candidate in data["candidates"])


@pytest.mark.parametrize("guess", [{}, {"item": ""}, {"item": ["a"]}, 7, None, ["a"]])
def test_a_guess_without_text_is_still_refused(talk_job, guess):
    answer = lambda request, _: wire(viewers(request, [guess]))
    _, job, data, _ = talk_job(reviewer(viewer=answer, repair=lambda request, _: request["invalid_output"]))
    assert set(data["style_review"]["outcomes"]) == {"viewer_unverified"}


@pytest.mark.parametrize(("broken", "outcome"), [
    (("discovery", "viewer"), "faithful"), (("discovery", "rank", "viewer"), "viewer_unverified"),
])
def test_the_check_gets_the_spare_repair_unless_the_ranking_took_it(talk_job, broken, outcome):
    """The first answer of each broken kind is unusable. Its repair, when there is one, is good."""
    good, left = reviewer(), set(broken)

    def respond(contents, manifest):
        request = payload(contents)
        if kind_of(request) == "repair":
            return good(request["original_request"], manifest)
        if kind_of(request) in left:
            left.remove(kind_of(request))
            return "nothing"
        return good(contents, manifest)

    _, job, data, _ = talk_job(respond)
    assert job.stages[2].model_repair_count == 2 and not left
    assert set(data["style_review"]["outcomes"]) == {outcome}


def test_a_failed_comparison_falls_back_to_turns_and_says_so(talk_job):
    _, job, data, _ = talk_job(reviewer(shortlist=lambda *_: "[]", repair=lambda *_: "[]"))
    assert data["selection_warning"]["code"] == "style_review_incomplete"
    assert len(data["candidates"]) == 3 and data["candidates"][0]["selection_method"] == "reviewed"


def test_an_unusable_ranking_leaves_the_order_of_the_comparison(talk_job):
    _, job, data, _ = talk_job(reviewer(rank=lambda *_: "nothing", repair=lambda *_: "nothing"))
    assert data["selection_method"] == "transcript_draft" and texts(data)[0] == BEST


@pytest.mark.parametrize(("title", "shown"), [
    ("He forgot the harbor", "He forgot the harbor"), ("  \"He forgot the harbor.\" ", "He forgot the harbor"),
    ("कितने सेकंड लगे", "कितने सेकंड लगे"), ("So good #shorts", None), ("Look <b>here</b>", None), ("x" * 81, None),
    ("Two\nlines", None), ("...", None), (7, None),
])
def test_clips_get_a_real_title(title, shown):
    from app.worker.moment_ranking import clean_title
    assert clean_title(title) == shown


def test_the_title_reaches_the_card(talk_job):
    def rank(request, _):
        first, second = request["cuts"][:2]
        return wire([ranked(first, title="How long a story takes"), ranked(second, title="Bad #title")])

    worker, job, data, _ = talk_job(reviewer(rank=rank), render=True)
    assert job.state == "completed", job.errors
    cards = worker.queue.results(job.id)["render"].data["clips"]
    assert [card["title"] for card in cards][0] == "How long a story takes"
    assert cards[1]["title"] == " ".join(cards[1]["recommendation"]["evidence_quote"].split()[:12])


def test_a_cut_the_check_extends_keeps_its_place_and_title(talk_job):
    longer = []

    def fidelity(request, _):
        answers = []
        for cut in request["cuts"]:
            short = BEST in wire(cut["cut"]) and len(cut["cut"]) == 1
            answers.append({"cut_id": cut["cut_id"], "verdict": "revise" if short else "faithful", "reason": "Checked.",
                            "evidence_refs": [(cut["before"] if short else cut["cut"])[-1]["ref"]],
                            **({"extend_start_to": cut["before"][-1]["ref"]} if short else {})})
            longer.append(short)
        return wire(answers)

    _, job, data, _ = talk_job(reviewer(fidelity=fidelity))
    first = data["candidates"][0]
    assert any(longer)
    assert [unit["text"] for unit in first["units"]] == [MOMENTS[6], BEST]
    assert first["title"] == "Nine seconds about the harbor"


def test_saved_order_and_labels_cannot_be_changed(talk_job, repo):
    worker, job, data, _ = talk_job(reviewer())
    results = worker.queue.results(job.id)
    source = repo.get_asset(results["import"].data["source_asset_id"])
    analysis = repo.get_speech_analysis(results["transcription"].data["analysis_id"])
    report = data["style_review"]
    for changed in ({"ranked": report["ranked"][::-1]}, {"needs_media": [report["ranked"][0]["cut_id"]]},
                    {"finalist_cut_ids": report["finalist_cut_ids"][1:]}):
        with pytest.raises(MediaError):
            style_render_candidates(saved_context(worker, job.id), {**data, "style_review": {**report, **changed}}, source, analysis)


def test_two_parts_are_read_at_a_time(talk_job):
    meeting, answer, met = threading.Barrier(2, timeout=8), reviewer(), []

    def respond(contents, manifest):
        if kind_of(payload(contents)) == "discovery" and payload(contents)["focus"][0] < 10:
            try:
                meeting.wait()
                met.append(True)
            except threading.BrokenBarrierError:
                pass
        return answer(contents, manifest)

    _, job, data, _ = talk_job(respond)
    assert len(met) == 2
    assert [entry["status"] for entry in data["discovery"]["batches"]] == ["completed"] * 4


def test_a_used_up_limit_stops_the_other_parts(talk_job):
    kinds = []

    def discovery(*_):
        raise MediaError("provider_usage_limit", "Your ChatGPT limit is used up.", stage="model")

    _, job, data, _ = talk_job(reviewer(kinds, discovery=discovery), focus_bytes=60, job_max_provider_calls=60)
    assert 1 <= len(kinds) <= 2 and not data.get("candidates")


def test_lines_tell_the_model_when_they_start(talk_job):
    _, _, _, calls = talk_job(reviewer())
    contents = min(calls, key=lambda item: payload(item).get("focus", [99])[0])
    request = payload(contents)
    assert "Suggest generously" in contents and request["lines"][0] == [1, 0, 4, MOMENTS[0]] and request["duration_seconds"] == [1, 35]
    assert "duration_us" not in request and "start second, spoken text" in contents


SECOND = 1_000_000


def lengthened(lines, setup, payoff, *, shortest=1, longest=88):
    dialogue, duration = timed_dialogue([(start * SECOND, end * SECOND, text) for start, end, text in lines])
    options = DialogueOptions(min_duration_us=shortest * SECOND, max_duration_us=longest * SECOND)
    result = build_style_cuts(dialogue, options, duration, "a" * 64, [proposed(dialogue, setup, payoff, payoff)],
                              version=LENGTHENED_CUT_VERSION)
    receipt, = result["proposals"]
    return [(cut["start_us"] // SECOND, cut["end_us"] // SECOND) for cut in result["cuts"]], receipt


CHAT = [(0, 3, "We are at the harbor."), (4, 7, "He said the boat is safe."), (8, 11, "Is it on fire?"),
        (12, 15, "Only on the left."), (60, 63, "Anyway."), (64, 66, "Lunch.")]


def test_a_cut_that_is_a_little_too_short_gets_the_lines_before_it():
    cuts, receipt = lengthened(CHAT, 3, 4)  # Seven seconds, and nobody named a length.
    assert cuts == [(4, 15)] and receipt["cited_edges"]["start_us"] == 8 * SECOND
    assert lengthened(CHAT, 2, 4)[0] == [(4, 15)]  # Long enough already.
    # The owner's own shortest length counts, and used to reject this cut.
    assert lengthened(CHAT, 2, 4, shortest=12)[0] == [(0, 15)]


def test_the_first_lines_get_the_line_after_them():
    assert lengthened(CHAT, 1, 2)[0] == [(0, 11)]


def test_a_lone_remark_is_not_padded_with_another_subject():
    cuts, receipt = lengthened(CHAT, 6, 6)
    assert cuts == [(64, 66)] and "cited_edges" not in receipt  # Two seconds, six too few.
    assert lengthened(CHAT, 5, 5, shortest=8)[0] == []  # The lines that would complete it are 45 seconds away.


def test_a_wished_length_adds_up_to_half_of_it():
    talk = [(index * 3, index * 3 + 3, f"Line number {index}.") for index in range(20)]
    assert lengthened(talk, 10, 13, shortest=20)[0] == [(18, 39)]  # Twelve seconds, and 20 were wished for.
    assert lengthened(talk, 10, 12, shortest=20)[0] == []  # Nine seconds would be padded with more than itself.


LINES_WITH_TIMES = [[5, 1, 40, "So you never lost?"], [6, 1, 43, "I've never lost a debate."], [7, 1, 45, "Does the other person know?"]]


@pytest.mark.parametrize(("quote", "anchor", "kept"), [
    ("Does the other person know", 7, (7, "Does the other person know")), ("never lost a debate!", 7, (6, "never lost a debate.")),
    ("a debate. Does the other", 7, (7, "Does the other person know?")), ("Nobody said this", 7, None)],
    ids=["exact", "another-line", "over-two-lines", "invented"])
def test_a_suggestion_survives_a_quote_from_the_line_beside_it(quote, anchor, kept):
    from app.worker.clip_prompts import style_proposals
    item = {"setup": 5, "anchor": anchor, "payoff": 7, "quote": quote, "reason": "It lands.", "needs_media": False}
    if kept is None:
        with pytest.raises(ValueError):
            style_proposals(wire([item]), LINES_WITH_TIMES, (5, 7))
        return
    found = style_proposals(wire([item]), LINES_WITH_TIMES, (5, 7))
    assert [(choice["anchor"], choice["quote"]) for choice in found] == [kept]
    assert style_proposals(wire(found), LINES_WITH_TIMES, (5, 7)) == found  # A saved answer reads the same again.
    if kept[0] != anchor or quote != kept[1]:  # Jobs planned before keep the strict rule.
        with pytest.raises(ValueError):
            style_proposals(wire([item]), [[row, section, text] for row, section, _, text in LINES_WITH_TIMES], (5, 7))


def test_the_stills_of_the_best_moments_reach_the_ranking(look_job, enabled):
    _, _, speech = enabled
    speech.body = wire(long_payload(TALK)).encode()
    answer, looked = reviewer(), []

    def look(contents):
        cuts = payload(contents)["cuts"]
        looked.extend(cuts)
        found = [{"cut_id": cut["cut_id"], "seen": f"Picture {cut['picture']} shows a crowd."} for cut in cuts[1:]]  # One is missing.
        return events({"type": "agent_message", "text": wire(found)})

    worker, job_id, calls, cards = look_job(look, answer=answer)
    assert worker.queue.plan_for(job_id).versions["clip_look"] == "moment-look-v2"
    assert [cut["cut_id"] for cut in looked] == [f"K{number}" for number in range(1, 9)]
    ranking = next(payload(contents) for contents, _ in calls if "max_choices" in payload(contents))
    assert [cut.get("seen") for cut in ranking["cuts"]] == [None] + [f"Picture {number} shows a crowd." for number in range(2, 9)]
    data = worker.queue.results(job_id)["selection"].data
    assert data["style_review"]["look"]["status"] == "looked" and data["style_review"]["complete"]
    assert cards[0]["seen"] == "Picture 8 shows a crowd." and "seen" not in cards[1]  # The best, and the one without a sentence.


@pytest.mark.parametrize("kind", ["discovery", "shortlist", "rank", "viewer", "fidelity"])
def test_a_bracket_too_many_costs_nothing(talk_job, kind):
    """ChatGPT ended a complete answer with one more "}" twice in a row, and every clip lost its check."""
    kinds, answer = [], reviewer()

    def respond(contents, manifest):
        kinds.append(kind_of(payload(contents)))
        return answer(contents, manifest) + ("}" if kinds[-1] == kind else "")

    _, _, data, _ = talk_job(respond)
    assert "repair" not in kinds and data["style_review"]["complete"] and texts(data)[0] == BEST


def test_other_extra_words_are_still_refused():
    from app.providers.model_output import model_json
    assert model_json('[{"a": 1}]} \n]') == [{"a": 1}]
    for broken in ('[{"a": 1}] [2]', '[{"a": 1}', '[1] and more', '{"a": 1, "a": 2}}'):
        with pytest.raises(ValueError):
            model_json(broken)


def test_titles_follow_the_language_that_is_spoken(talk_job):
    _, _, _, calls = talk_job(reviewer())
    ranking = next(contents for contents in calls if "max_choices" in payload(contents))
    assert payload(ranking)["spoken_language"] == "en" and "same\nlanguage and script as evidence_quote" in ranking


def test_a_moment_that_only_the_comments_name_is_compared_too(talk_job, repo, long_source, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(AssetService, "import_youtube", import_youtube)
        with frozen_youtube(patch, long_source, capture=False):
            source = AssetService(repo).import_youtube(URL)
    monkeypatch.setattr(AssetService, "import_youtube", lambda *_: source)
    fixture_path(repo, source, ADAPTER).write_text(wire(fixture_data(source, [[comment("1:52 😂", "one")]])), encoding="utf-8")
    kinds = []

    def discovery(request, manifest):  # The finder misses the best moment.
        return wire([{"setup": line[0], "anchor": line[0], "payoff": line[0], "quote": line[-1], "reason": "A story.", "needs_media": False}
                     for line in request["lines"] if request["focus"][0] <= line[0] <= request["focus"][1] and line[-1] != BEST][:8])

    def evidence(request, manifest):
        line = next(line for group in request["neighborhoods"] for line in group if line[-1] == BEST)
        assert line[2] == 109  # The second it starts at.
        return wire([{"setup": line[0], "anchor": line[0], "payoff": line[0], "quote": BEST, "reason": "It lands.", "needs_media": False}])

    _, _, data, _ = talk_job(reviewer(kinds, discovery=discovery, evidence=evidence), clip_evidence_youtube_comments=True)
    assert kinds.count("evidence") == 1 and data["clip_evidence"]["applied"]
    assert data["style_review"]["compared"] == len(MOMENTS) and texts(data)[0] == BEST


@pytest.mark.parametrize("part", ["discovery", "shortlist", "rank", "viewer", "fidelity"])
def test_a_used_up_limit_waits_and_loses_nothing(scan_job, monkeypatch, part):
    monkeypatch.setenv("CLIPR_CHATGPT_WAIT_HOURS", "6")
    get_settings.cache_clear()
    used_up, refused, answer = [True], [], reviewer()

    def respond(contents, manifest):
        if used_up[0] and (refused or kind_of(payload(contents)) == part):  # Once used up, every request is refused.
            refused.append(contents)
            raise ProviderError("provider_usage_limit", "Your ChatGPT limit is used up.", stage="model", status=429, retryable=True,
                                retry_after_us=3600 * SECOND)
        return answer(contents, manifest)

    worker, job_id, calls = scan_job(respond, max_clips=3, focus_bytes=430, speech_lines=TALK, style_review=True)
    worker.queue.settings = replace(worker.queue.settings, chatgpt_wait_hours=6)
    worker.run_once()
    job = worker.queue.repository.get_job(job_id)
    assert job.state == "queued" and job.stages[2].state == "waiting_retry", job.errors
    answered, used_up[0] = [call for call in calls if call not in refused], False
    worker.queue.clock.advance(3601)
    assert worker.run_once()
    data = worker.queue.results(job_id)["selection"].data
    assert data["style_review"]["complete"] and texts(data)[0] == BEST and len(data["candidates"]) == 3
    # What was answered before the wait is not asked again.
    assert all(calls.count(call) == 1 for call in answered)

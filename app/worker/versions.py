"""Capture output-affecting implementations when a real workflow is submitted."""
from app.core.settings import get_settings
from app.domain.clip_evidence import ADAPTER_VERSIONS, CLIP_EVIDENCE_VERSION, SUPPLIED_EVIDENCE_VERSION
from app.domain.clip_scan import CLIP_SCAN_VERSION, TIMED_SCAN_VERSION
from app.domain.dialogue import (
    BOUNDARY_VERSION, LEGACY_TRANSCRIPT_PROMPT_VERSION, PASSAGE_PROMPT_VERSION, PROMPT_VERSION, SELECTOR_VERSION,
    TRANSCRIPT_PROMPT_VERSION, TRANSCRIPT_SELECTOR_VERSION,
)
from app.domain.dialogue_discovery import (
    LENGTHENED_CUT_VERSION, RANK_PROMPT_VERSION, RANK_VERSION, REVIEW_PROMPT_VERSION, REVIEW_VERSION, SCAN_PROMPT_VERSION, SCAN_VERSION,
    STYLE_CUT_VERSION,
)
from app.domain.video_background import BACKGROUND_VERSION
from app.domain.timeline import BIG_LOOK, CLASSIC_LOOK
from app.domain.shots import SHOT_DETECTOR_VERSION
from app.media.shot_framing import (
    FACE_COMPOSITION_VERSION, LEGACY_SHOT_COMPOSITION_VERSION, SHOT_CAPTION_CLEARANCE_VERSION, SHOT_COMPOSITION_VERSION,
    SHOT_PANEL_VERSION,
)
from app.media.subject_tracking import FACE_REGIONS_VERSION, SHOT_REGIONS_VERSION, TRACKER_VERSION
from app.media.export import EXPORT_VERSION
from app.media.loudness import LOUDNESS_VERSION
from app.media.versions import CAPTION_LOOK_VERSION, render_fingerprints
from app.storage.scene_asset_service import SCENE_ASSET_VERSION, IMAGE_REQUEST_VERSION, STOCK_REQUEST_VERSION
from app.providers.narration_alignment import ALIGNMENT_VERSION
from app.providers.edge_narration import EdgeNarrationProvider

STYLE_SELECTOR_VERSION = "dialogue-style-v1"
STYLE_PROMPT_VERSION = "dialogue-style-prompts-v1"
STYLE_PASSAGE_PROMPT_VERSION = "dialogue-style-prompts-v2"
STYLE_RESPONSE_VERSION = "dialogue-style-responses-v1"
STYLE_REVIEW_VERSION = "dialogue-style-review-v1"  # Checks up to 12 cuts, taken in turns from each part, and then ranks them.
COMPARED_REVIEW_VERSION = "dialogue-style-review-v2"  # Compares every cut, ranks the best and checks the winners.
COVERED_PHRASES_VERSION = "covered-phrases-v1"
FAN_VIEWER_VERSION = "fan-viewer-v1"
WEB_NOTES_VERSION = "web-notes-v1"
DOUBTFUL_LINES_VERSION = "doubtful-lines-v1"  # The finder is told which lines the transcription was unsure of.
MOMENT_LOOK_VERSION = "moment-look-v1"
REACTION_LOOK_VERSION = "moment-look-v2"  # Nine stills, chosen where the picture changes.
EARLIER_SHOT_CROP_VERSION = "shot-crop-v1"  # One crop for each shot, and photos count as people.
TWO_SIDES_CROP_VERSION = "shot-crop-v2"  # Misses cuts in dark scenes.
DARK_CUTS_CROP_VERSION = "shot-crop-v3"  # Somebody who sits still can count as a photo.
SHOT_CROP_VERSION = "shot-crop-v4"
OWN_SUBTITLES_VERSION = "trim-own-subtitles-v1"
CAPTIONS_BESIDE_FACES_VERSION = "captions-beside-faces-v1"
CLIP_ENCODING_VERSION = "veryfast-crf16-v1"
STYLE_DISCOVERY_VERSION_FIELDS = (
    "dialogue_boundaries", "clip_selector", "clip_scan", "clip_prompt", "clip_response", "clip_phrase_review",
)


def style_discovery_versions(versions):
    fields = STYLE_DISCOVERY_VERSION_FIELDS + tuple(key for key in ("clip_passages", "clip_viewer", "clip_doubtful") if key in versions)
    return {key: versions[key] for key in fields}


def planned_caption_look(plan):
    """Jobs submitted before the big captions keep the classic look, including in later edits."""
    return BIG_LOOK if plan and ("caption_look" in plan.versions or "caption_look" in plan.parameters) else CLASSIC_LOOK


def planned_shot_crop(plan):
    """How a job's shots were cropped, or None for jobs with one crop for the whole clip."""
    return plan.versions.get("clip_shot_crop") if plan else None


def planned_selection(plan):
    """How a job chooses its moments. Earlier jobs named neither and keep the earlier way."""
    return {"compare_all": plan.versions.get("clip_style_review") == COMPARED_REVIEW_VERSION,
            "line_times": plan.versions.get("clip_scan") == TIMED_SCAN_VERSION}


def planned_clip_output(plan):
    """How a job's clips are compressed and levelled. Earlier jobs named neither and keep the earlier way."""
    return {"fast_encode": "clip_encoding" in plan.versions, "even_loudness": "clip_loudness" in plan.versions,
            "trim_subtitles": "clip_own_subtitles" in plan.versions, "beside_faces": "clip_caption_faces" in plan.versions}


def workflow_versions(workflow, settings=None, *, legacy_selection=False, audio_evidence=True, source_scan=None,
                      whole_transcript=None, style_clips=None, style_scan=True, style_cuts=True, style_review=True,
                      clip_evidence_adapters=None,
                      independent_review=True, audience_ranking=True, shot_analysis=None, shot_composition=None,
                      shot_regions=True, screen_regions=True, shot_caption_clearance=True, shot_panels=True,
                      transcript_framing=True, fit_caption_band=True, transcript_payoffs=True, fill_frame=True, big_captions=True,
                      shot_crop=None, fast_encode=None, even_loudness=None, trim_subtitles=None, beside_faces=None,
                      background=True, fan_viewer=True, web_notes=None, moment_look=None, compare_all=None, line_times=None, doubtful=None,
                      passage_shortlist=None, phrase_review=True, passage_prompt=PASSAGE_PROMPT_VERSION):
    settings = settings or get_settings()
    if style_clips is None:
        style_clips = settings.style_clips_enabled
    if passage_shortlist is None:
        passage_shortlist = settings.single_pass_clips
    if whole_transcript is None:
        whole_transcript = settings.whole_transcript_clips
    if source_scan is None:
        source_scan = not (settings.single_pass_clips or whole_transcript)
    cli_route = settings.uses_codex_cli
    style_passages = style_clips and style_scan and passage_shortlist and not whole_transcript
    shot_composition = settings.shot_framing_enabled if shot_composition is None else shot_composition
    result = {"schema": "1", "renderer": EXPORT_VERSION}
    if workflow in {"template_video", "script_video", "clip_extraction", "preview", "export"}:
        try:
            result.update(render_fingerprints(settings))
        except FileNotFoundError:
            result.update(font="unavailable", ffmpeg="unavailable")
    if workflow in {"template_video", "script_video"}:
        result.update(narration=EdgeNarrationProvider.version, alignment=ALIGNMENT_VERSION)
    if workflow == "clip_extraction" and not legacy_selection:
        result.update(dialogue_boundaries=BOUNDARY_VERSION)
        if fill_frame:
            result["clip_framing"] = "portrait-fill-v1"
            if settings.clip_shot_crop if shot_crop is None else shot_crop:
                # A submitted job names its own version.
                result["clip_shot_crop"] = (shot_crop if isinstance(shot_crop, str)
                                            else TWO_SIDES_CROP_VERSION if not settings.clip_dark_cuts
                                            else SHOT_CROP_VERSION if settings.clip_still_people else DARK_CUTS_CROP_VERSION)
                if settings.clip_trim_subtitles if trim_subtitles is None else trim_subtitles:
                    result["clip_own_subtitles"] = OWN_SUBTITLES_VERSION
                if big_captions and (settings.clip_captions_beside_faces if beside_faces is None else beside_faces):
                    result["clip_caption_faces"] = CAPTIONS_BESIDE_FACES_VERSION
        if settings.clip_fast_encode if fast_encode is None else fast_encode:
            result["clip_encoding"] = CLIP_ENCODING_VERSION
        if settings.clip_even_loudness if even_loudness is None else even_loudness:
            result["clip_loudness"] = LOUDNESS_VERSION
        if fit_caption_band:
            result["fit_caption_band"] = "fit-caption-band-v1"
        if big_captions:
            result["caption_look"] = CAPTION_LOOK_VERSION
        if style_clips:
            prompt = STYLE_PASSAGE_PROMPT_VERSION if style_passages else STYLE_PROMPT_VERSION
            result.update(clip_selector=STYLE_SELECTOR_VERSION, clip_prompt=prompt,
                          clip_response=STYLE_RESPONSE_VERSION, clip_phrase_review=COVERED_PHRASES_VERSION)
            if background:
                result["clip_background"] = BACKGROUND_VERSION
                if web_notes is None:
                    web_notes = cli_route
                if web_notes:
                    result["clip_web_notes"] = WEB_NOTES_VERSION
            if fan_viewer:
                result["clip_viewer"] = FAN_VIEWER_VERSION
            if style_passages:
                result["clip_passages"] = PASSAGE_PROMPT_VERSION
            if style_scan:
                if fan_viewer and (settings.clip_doubtful_lines if doubtful is None else doubtful):
                    result["clip_doubtful"] = DOUBTFUL_LINES_VERSION
                line_times = settings.clip_line_times if line_times is None else line_times
                compare_all = fan_viewer and (settings.clip_compare_all if compare_all is None else compare_all)
                result["clip_scan"] = TIMED_SCAN_VERSION if line_times else CLIP_SCAN_VERSION
                if style_cuts:
                    result["clip_cuts"] = LENGTHENED_CUT_VERSION if line_times else STYLE_CUT_VERSION
                    if style_review:
                        result["clip_style_review"] = COMPARED_REVIEW_VERSION if compare_all else STYLE_REVIEW_VERSION
                        if fan_viewer and (cli_route if moment_look is None else moment_look):
                            result["clip_look"] = REACTION_LOOK_VERSION if compare_all else MOMENT_LOOK_VERSION
                        adapters = (tuple(adapter for adapter in ADAPTER_VERSIONS if getattr(settings, f"clip_evidence_{adapter}"))
                                    if clip_evidence_adapters is None else clip_evidence_adapters)
                        if adapters:
                            result["clip_evidence"] = SUPPLIED_EVIDENCE_VERSION if style_passages else CLIP_EVIDENCE_VERSION
                            result.update({f"clip_evidence_{adapter}": ADAPTER_VERSIONS[adapter] for adapter in adapters})
        elif source_scan:
            if independent_review and audience_ranking:
                result.update(clip_selector=RANK_VERSION, clip_prompt=RANK_PROMPT_VERSION)
            elif independent_review:
                result.update(clip_selector=REVIEW_VERSION, clip_prompt=REVIEW_PROMPT_VERSION)
            else:
                result.update(clip_selector=SCAN_VERSION, clip_prompt=SCAN_PROMPT_VERSION)
        elif whole_transcript:
            result.update(clip_selector=TRANSCRIPT_SELECTOR_VERSION,
                          clip_prompt=TRANSCRIPT_PROMPT_VERSION if transcript_payoffs else LEGACY_TRANSCRIPT_PROMPT_VERSION)
        else:
            result.update(clip_selector=SELECTOR_VERSION,
                          clip_prompt=passage_prompt if passage_shortlist else PROMPT_VERSION)
            if passage_shortlist and phrase_review:
                result["clip_phrase_review"] = COVERED_PHRASES_VERSION
        # New style jobs find the shots of each clip by themselves. The analysis of the whole video is much
        # slower and would fail on long ones, so only CLIPR_SHOT_FRAMING_ENABLED still asks for it.
        default_shot_analysis = ((source_scan and not style_clips and independent_review and audience_ranking)
                                 or ((style_clips or not source_scan) and shot_composition and transcript_framing))
        capture_shots = default_shot_analysis
        # A captured style plan restores its shot decision independently of selector flags.
        if shot_analysis is not None:
            capture_shots = shot_analysis and (style_clips or default_shot_analysis)
        if capture_shots:
            result.update(shot_detection=SHOT_DETECTOR_VERSION, subject_tracking=TRACKER_VERSION)
            if shot_regions:
                result["shot_regions"] = SHOT_REGIONS_VERSION if screen_regions else FACE_REGIONS_VERSION
            if shot_composition:
                composition = SHOT_COMPOSITION_VERSION if screen_regions else FACE_COMPOSITION_VERSION
                result["shot_composition"] = composition if shot_regions else LEGACY_SHOT_COMPOSITION_VERSION
                if transcript_framing:
                    result["transcript_framing"] = "transcript-shot-layout-v1"
                if shot_regions and screen_regions and shot_caption_clearance:
                    result["shot_caption_clearance"] = SHOT_CAPTION_CLEARANCE_VERSION
                    if shot_panels:
                        result["shot_panels"] = SHOT_PANEL_VERSION
        if audio_evidence and (style_passages or result["clip_selector"] not in {TRANSCRIPT_SELECTOR_VERSION, STYLE_SELECTOR_VERSION}):
            from audio_analyzer import AUDIO_EVIDENCE_VERSION
            result["clip_audio"] = AUDIO_EVIDENCE_VERSION
    if workflow == "script_video":
        result.update(scene_assets=SCENE_ASSET_VERSION, image_request=IMAGE_REQUEST_VERSION, stock_request=STOCK_REQUEST_VERSION)
    return result

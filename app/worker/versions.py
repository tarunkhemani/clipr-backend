"""Capture output-affecting implementations when a real workflow is submitted."""
from app.core.settings import get_settings
from app.domain.dialogue import (
    BOUNDARY_VERSION, LEGACY_TRANSCRIPT_PROMPT_VERSION, PASSAGE_PROMPT_VERSION, PROMPT_VERSION, SELECTOR_VERSION,
    TRANSCRIPT_PROMPT_VERSION, TRANSCRIPT_SELECTOR_VERSION,
)
from app.domain.dialogue_discovery import (
    RANK_PROMPT_VERSION, RANK_VERSION, REVIEW_PROMPT_VERSION, REVIEW_VERSION, SCAN_PROMPT_VERSION, SCAN_VERSION,
)
from app.domain.shots import SHOT_DETECTOR_VERSION
from app.media.shot_framing import (
    FACE_COMPOSITION_VERSION, LEGACY_SHOT_COMPOSITION_VERSION, SHOT_CAPTION_CLEARANCE_VERSION, SHOT_COMPOSITION_VERSION,
    SHOT_PANEL_VERSION,
)
from app.media.subject_tracking import FACE_REGIONS_VERSION, SHOT_REGIONS_VERSION, TRACKER_VERSION
from app.media.export import EXPORT_VERSION
from app.media.versions import render_fingerprints
from app.storage.scene_asset_service import SCENE_ASSET_VERSION, IMAGE_REQUEST_VERSION, STOCK_REQUEST_VERSION
from app.providers.narration_alignment import ALIGNMENT_VERSION
from app.providers.edge_narration import EdgeNarrationProvider


def workflow_versions(workflow, settings=None, *, legacy_selection=False, audio_evidence=True, source_scan=None,
                      whole_transcript=None,
                      independent_review=True, audience_ranking=True, shot_analysis=True, shot_composition=None,
                      shot_regions=True, screen_regions=True, shot_caption_clearance=True, shot_panels=True,
                      transcript_framing=True, fit_caption_band=True, transcript_payoffs=True, fill_frame=True,
                      passage_shortlist=None, phrase_review=True, passage_prompt=PASSAGE_PROMPT_VERSION):
    settings = settings or get_settings()
    if passage_shortlist is None:
        passage_shortlist = settings.single_pass_clips
    if whole_transcript is None:
        whole_transcript = settings.whole_transcript_clips
    if source_scan is None:
        source_scan = not (settings.single_pass_clips or whole_transcript)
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
        if fit_caption_band:
            result["fit_caption_band"] = "fit-caption-band-v1"
        if source_scan:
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
                result["clip_phrase_review"] = "covered-phrases-v1"
        if shot_analysis and (result["clip_selector"] == RANK_VERSION or
                              (not source_scan and shot_composition and transcript_framing)):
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
        if audio_evidence and result.get("clip_selector") != TRANSCRIPT_SELECTOR_VERSION:
            from audio_analyzer import AUDIO_EVIDENCE_VERSION
            result["clip_audio"] = AUDIO_EVIDENCE_VERSION
    if workflow == "script_video":
        result.update(scene_assets=SCENE_ASSET_VERSION, image_request=IMAGE_REQUEST_VERSION, stock_request=STOCK_REQUEST_VERSION)
    return result

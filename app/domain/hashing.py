"""Deterministic dependencies, independent of mutable project names/revision numbers."""
import hashlib
import json
from dataclasses import asdict

from pydantic import BaseModel

from app.domain.output_transform import NORMAL_RATE, OutputRates
from app.domain.timeline import EditSnapshot


def digest(value) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def dependency_hashes(snapshot: EditSnapshot, asset_hashes: dict[str, str], *, language: str,
                      profile: str, versions: dict[str, str] | None = None,
                      output_rates: dict[str, OutputRates] | None = None) -> dict[str, str]:
    """Edit dependencies, independent of unrelated assets and mutable revisions.

    Visual preparation and narration timing are separate. Displayed captions do
    not change spoken words; a new voice does not discard an approved visual.
    Version values describe the actual provider/model/prompt/renderer in use.
    """
    versions = {"schema": "1", "transcription": "1", "selection": "1", "narration": "1",
                "alignment": "1", "visuals": "1", "captions": "captions-v1", "framing": "framing-v1",
                "renderer": "ass-original-export-v4", "preset": "timeline-mp4-v1", **(versions or {})}
    result = {}

    def key(stage, payload, *dependencies):
        result[stage] = digest({"stage": stage, "version": versions.get(stage.split(":")[0], "1"),
                                "schema": versions["schema"], "inputs": payload,
                                "dependencies": {d: result[d] for d in dependencies}})

    def asset(asset_id):
        return {"id": asset_id, "sha256": asset_hashes[asset_id]} if asset_id else None

    sources = {t.asset_id for t in snapshot.transcripts}
    sources.update(i.asset_id for s in snapshot.sequences for i in s.items if i.source and not i.scene_id)
    # Before any edit/analysis exists the attached originals are the inputs.
    # Later, adding visual candidates or changing one scene is independent.
    if not sources and not (snapshot.script or snapshot.scenes or snapshot.sequences):
        sources.update(snapshot.asset_ids)
    key("transcription", {"sources": [asset(a) for a in sorted(sources)], "language": language})
    key("selection", {"transcripts": [t.model_dump(mode="json") for t in snapshot.transcripts],
                      "prompt": snapshot.settings.selection_prompt, "model": snapshot.settings.selection_model,
                      "profile": profile}, "transcription")
    key("narration", {"script": [w.model_dump() for w in snapshot.script], "voice": snapshot.settings.voice,
                      "rate": snapshot.settings.voice_rate, "language": language})
    key("alignment", {"script": [w.model_dump() for w in snapshot.script]}, "narration")
    for scene in snapshot.scenes:
        key(f"visuals:{scene.id}", {"brief": scene.visual_brief, "asset": asset(scene.selected_asset_id),
            "intentional_black": scene.intentional_black,
            "script": [w.model_dump() for w in snapshot.script if w.id in scene.script_word_ids]})
        key(f"scene_timing:{scene.id}", {"timeline": scene.timeline.model_dump(), "words": scene.script_word_ids}, "alignment")
    for sequence in snapshot.sequences:
        narrated = sequence.narration_required or any(a.role == "narration" for a in sequence.audio)
        caption_sources = {a.asset_id for a in sequence.audio if a.role == "narration"} if narrated else {
            i.asset_id for i in sequence.items if i.source and not i.scene_id}
        cuts = []
        for item in sequence.items:
            cut = item.model_dump(exclude={"crop", "framing", "panels", "framing_review", "protected_regions", "framing_override"}, mode="json")
            if item.scene_id:
                # Caption occurrences come from the narration, not the selected
                # scene image/video or its alternative candidates.
                cut.pop("asset_id", None)
                cut.pop("intentional_black", None)
            cuts.append(cut)
        key(f"captions:{sequence.id}", {"cues": [c.model_dump(mode="json") for c in sequence.captions],
                                       "style": sequence.caption_style.model_dump(),
                                       "canvas": [sequence.width, sequence.height, sequence.duration_us, sequence.frame_rate.model_dump()],
                                       "transcripts": [t.model_dump(mode="json") for t in snapshot.transcripts if t.asset_id in caption_sources],
                                       "protected_areas": [p.model_dump() for p in sequence.protected_areas],
                                       "cuts": cuts}, "alignment" if narrated else "transcription")
        key(f"framing:{sequence.id}", {"items": [i.model_dump(mode="json", exclude={"framing_override"}) for i in sequence.items],
                                      "assets": [asset(i.asset_id) for i in sequence.items],
                                      "format": [sequence.width, sequence.height, sequence.frame_rate.model_dump()]})
        scene_keys = [f"{kind}:{i.scene_id}" for i in sequence.items if i.scene_id for kind in ("visuals", "scene_timing")]
        rates = (output_rates or {}).get(sequence.id)
        transform = {name: rate for name, rate in asdict(rates).items() if rate != NORMAL_RATE} if rates else {}
        key(f"render:{sequence.id}", {"sequence": sequence.model_dump(mode="json", exclude={"captured_clip": True, "items": {"__all__": {"framing_override"}}}),
                                     "versions": {k: versions[k] for k in ("schema", "renderer", "preset", "font", "ffmpeg") if k in versions},
                                     "audio": [asset(a.asset_id) for a in sequence.audio],
                                     **({"output_transform_v1": transform} if transform else {})},
            f"captions:{sequence.id}", f"framing:{sequence.id}", *scene_keys)
    return result

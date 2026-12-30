"""Show the model a few stills of each checked cut before it ranks them.

The answer says only what is visible. On session 7's samples the model described the right picture even when it was
attached to the wrong cut, but it also said that the wrong picture matched. So it is never asked whether a moment works on
screen, and a cut that depends on sound or picture keeps its label.
The look is optional. When it fails, or requests or time run short, ranking goes on from the words.
"""
from functools import partial
from pathlib import Path
import tempfile

from app.media.errors import JobCancelled, MediaError
from app.media.moment_frames import moment_sheet
from app.media.probe import probe_media
from app.providers.model_output import ModelOutputRuleError, model_json
from app.storage.repository import StoreError
from app.worker.dialogue_selection import cut_labels
from app.worker.queue import LeaseLost

MAX_LOOKS = 12
MAX_SEEN = 240


def seen_by_cut(raw, offered):
    """Return {cut_id: what is visible} with one sentence for every offered cut."""
    records = model_json(raw)
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ModelOutputRuleError("Return one JSON array with one object per cut.")
    wanted, found = {cut["cut_id"] for cut in offered}, {}
    for item in records:
        cut_id, seen = item.get("cut_id"), item.get("seen")
        if not isinstance(cut_id, str) or cut_id not in wanted or cut_id in found:
            raise ModelOutputRuleError("Return exactly one object per supplied cut_id.")
        if not isinstance(seen, str) or not seen.strip() or len(seen) > MAX_SEEN:
            raise ModelOutputRuleError(f"Describe the picture in seen, in 1 to {MAX_SEEN} characters.")
        found[cut_id] = " ".join(seen.split())
    if found.keys() != wanted:
        raise ModelOutputRuleError("Return exactly one object per supplied cut_id.")
    return found


def seen_by_label(raw, aliases):
    """Like `seen_by_cut` for short labels, but one missing or unusable sentence costs only that cut."""
    records = model_json(raw)
    if isinstance(records, dict):
        records = [{"cut_id": key, "seen": value} for key, value in records.items()]  # The saved form of an answer.
    if not isinstance(records, list):
        raise ModelOutputRuleError("Return one JSON array with one object per cut.")
    found = {}
    for item in records:
        cut_id, seen = (item.get("cut_id"), item.get("seen")) if isinstance(item, dict) else (None, None)
        cut_id = aliases.get(cut_id, cut_id) if isinstance(cut_id, str) else None
        if cut_id in aliases.values() and cut_id not in found and isinstance(seen, str) and seen.strip():
            found[cut_id] = " ".join(seen.split())[:MAX_SEEN]
    if not found:
        raise ModelOutputRuleError("Return one object per supplied cut_id, with what the picture shows in seen.")
    return found


def look_at_moments(context, source, prompts, request, cuts, media, *, reactions=False):
    """Return a receipt whose `seen` maps cut IDs to what the stills show. `media` lists the labelled cuts, which go first."""
    # The labelled cuts go first, unless the cuts already come in the order of a comparison.
    chosen = (list(cuts) if reactions else sorted(cuts, key=lambda cut: cut["cut_id"] not in media))[:MAX_LOOKS]
    receipt = {"status": "no_cuts", "seen": {}}
    if not chosen:
        return receipt
    try:
        with tempfile.TemporaryDirectory(prefix="clipr-look-") as folder:
            _, path = context.repository.asset_path(source.id)
            video, offered, sheets = probe_media(path, required=("video",)), [], []
            for cut in chosen:
                context.check()
                number = len(sheets) + 1
                sheet = Path(folder) / f"{number}.jpg"
                if moment_sheet(path, video, cut["start_us"], cut["end_us"], number, sheet, reactions=reactions):
                    sheets.append(sheet)
                    offered.append({"cut_id": cut["cut_id"], "picture": number,
                                    "seconds": round((cut["end_us"] - cut["start_us"]) / 1e6, 1), "text": cut["text"]})
            if not sheets:
                return {**receipt, "status": "no_frames"}
            read = partial(seen_by_cut, offered=offered)
            if reactions:
                offered, aliases = cut_labels(offered, True)
                read = partial(seen_by_label, aliases=aliases)
            key, seen, reused = request("look", prompts.look(offered), read, images=sheets)
    except (JobCancelled, LeaseLost, StoreError):
        raise
    except (MediaError, OSError) as error:
        context.check()
        code = getattr(error, "code", "frames_unavailable")
        if code == "process_cancelled":
            raise
        return {**receipt, "status": "failed", "error_code": code}
    return {"status": "looked", "key": key, "reused": reused, "seen": seen}

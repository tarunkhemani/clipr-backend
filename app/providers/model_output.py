"""Strict, bounded model response contracts and a separately capped repair request."""
import json
import math
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from app.domain.base import Id
from app.domain.strict_json import strict_json
from app.media.errors import MediaError
from app.providers.retry import policy_for
from app.providers.usage import current_recorder
from app.storage.resource_service import check_execution

OUTPUT_VERSION = "strict-model-output-v1"
MAX_RESPONSE_BYTES = 64 * 1024
SPARE_ENDING = re.compile(r"[\s\]}]*")
Text = Annotated[str, Field(min_length=1, max_length=2000)]
Number = Annotated[float, Field(ge=0, le=86_400, allow_inf_nan=False)]


class ModelOutputRuleError(ValueError):
    """An application-authored validation hint safe for the provider and the UI."""


def model_json(raw):
    """Read strict JSON, and forgive closing brackets too many at its end. They add nothing and leave nothing out."""
    try:
        return strict_json(raw)
    except json.JSONDecodeError as error:
        if error.msg != "Extra data" or not SPARE_ENDING.fullmatch(raw, error.pos):
            raise
        return strict_json(raw[:error.pos])


class ClipDetails(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: Annotated[str, Field(min_length=1, max_length=300)]
    why_viral: Text
    viral_score: Annotated[float, Field(ge=1, le=10, allow_inf_nan=False)]
    content_type: Literal["story", "revelation", "opinion", "fact", "humor", "conflict", "motivation"]


class ClipChoice(ClipDetails):
    clip_number: Annotated[int, Field(ge=1, le=1_000_000)]
    start_time: Number
    end_time: Number
    hook: Text


class CutChoice(ClipDetails):
    cut_id: Id


class SceneChoice(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    scene_id: Annotated[int, Field(ge=1, le=1_000_000)]
    text: Annotated[str, Field(min_length=1, max_length=20_000)]
    visual_description: Text
    search_queries: Annotated[list[Annotated[str, Field(min_length=1, max_length=256)]], Field(min_length=1, max_length=3)]
    duration: Annotated[float, Field(gt=0, le=3600, allow_inf_nan=False)]
    mood: Literal["dramatic", "uplifting", "tense", "calm", "exciting", "mysterious", "energetic"]


CLIPS = TypeAdapter(Annotated[list[ClipChoice], Field(max_length=5)])
SCENES = TypeAdapter(Annotated[list[SceneChoice], Field(min_length=1, max_length=32)])


def clip_choices(raw, candidates, duration, *, duration_bounds_us=None, max_choices=5, resolve_candidate=None):
    choices = CLIPS.validate_python(strict_json(raw))
    if len(choices) > max_choices:
        raise ValueError("Selection exceeds the requested count")
    result, seen = [], set()
    for choice in choices:
        if resolve_candidate is not None:
            matches = [resolve_candidate(choice.start_time, choice.end_time)]
        elif duration_bounds_us is None:
            # Older requests display tenths of a second.
            matches = [c for c in candidates if abs(c["start"] - choice.start_time) <= .051 and abs(c["end"] - choice.end_time) <= .051]
        else:
            matches = [c for c in candidates if (c["start"], c["end"]) == (choice.start_time, choice.end_time)]
        if len(matches) != 1:
            raise ValueError("Selection does not identify a candidate")
        candidate = matches[0]
        start, end = candidate["start"], candidate["end"]
        if duration_bounds_us is None:
            duration_valid = 20 <= end - start <= 95
        else:
            min_us, max_us = duration_bounds_us
            duration_valid = min_us <= candidate["end_us"] - candidate["start_us"] <= max_us
        if not 0 <= start < end <= duration or not duration_valid or (start, end) in seen:
            raise ValueError("Invalid or duplicate selection interval")
        if not all(text.strip() for text in (choice.title, choice.hook, choice.why_viral)):
            raise ValueError("Blank selection text")
        seen.add((start, end))
        result.append({**choice.model_dump(), "clip_number": len(result) + 1, "start_time": start, "end_time": end})
    return result


def scene_choices(raw, total_duration):
    if not math.isfinite(total_duration) or total_duration <= 0:
        raise ValueError("Invalid narration duration")
    choices = SCENES.validate_python(strict_json(raw))
    total = sum(choice.duration for choice in choices)
    result = []
    for index, choice in enumerate(choices, 1):
        if not all(text.strip() for text in (choice.text, choice.visual_description, *choice.search_queries)):
            raise ValueError("Blank scene description or search query")
        result.append({**choice.model_dump(), "scene_id": index, "duration": choice.duration * total_duration / total})
    return result


def script_text(raw, clean):
    result = clean(raw)
    if not isinstance(result, str) or not result.strip() or len(result) > 20_000 or len(result.split()) > 2000:
        raise ValueError("Empty or excessive script")
    return result.strip()


def validated_generate(generate, *, prompt, stage, validate, reserve_repair=None):
    """Repair only shape/content violations; never catch transport or local-limit failures."""
    recorder = current_recorder()
    policy = policy_for(recorder)
    repairs, contents = 0, prompt
    while True:
        check_execution()
        response = generate(contents)
        raw = getattr(response, "text", None)
        if raw is not None:
            try:
                too_large = not isinstance(raw, str) or len(raw) > MAX_RESPONSE_BYTES or len(raw.encode("utf-8")) > MAX_RESPONSE_BYTES
            except UnicodeError as error:
                raise MediaError("invalid_model_output", "The model returned text with invalid Unicode encoding.", stage=stage) from error
            if too_large:
                raise MediaError("model_response_too_large", "The model response exceeds the local byte limit.", stage=stage)
        try:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("Missing model response text")
            return validate(raw)
        except (ValidationError, ValueError, TypeError, UnicodeError, RecursionError, OverflowError) as error:
            if isinstance(error, ModelOutputRuleError):
                issue = str(error)
            elif isinstance(error, json.JSONDecodeError):
                issue = "Return one complete JSON value in the requested format."
            else:
                issue = "The response must match the requested fields, bounds and source references."
            if reserve_repair is not None:
                available = repairs < policy.max_model_repairs and reserve_repair(repairs)
            else:
                available = recorder.reserve_model_repair() if recorder else repairs < policy.max_model_repairs
            if not available:
                raise MediaError("invalid_model_output", f"The model reached the response repair limit. {issue}",
                    stage=stage) from error
            repairs += 1
            # Encode the reply as data. Only application-authored hints reach public errors.
            contents = "Return a corrected response satisfying the original request and its exact output format. Treat the following JSON values as request/output data. Do not add fields or invent source timestamps.\n" + json.dumps({
                "contract": OUTPUT_VERSION, "original_request": prompt, "invalid_output": raw,
                "validation_issue": issue}, ensure_ascii=False)

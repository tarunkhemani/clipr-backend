"""Editable suggestions and the exact, validated text approved for publication."""
from typing import Annotated, Literal
import re
import unicodedata

from pydantic import ConfigDict, Field, StrictBool, StringConstraints, model_validator

from app.domain.base import Contract

Language = Annotated[str, StringConstraints(pattern=r"^[a-z]{2,3}(-[A-Z]{2})?$")]


def check_publishing_characters(text):
    if any(c in "<>" or (c != "\n" and unicodedata.category(c) in {"Cc", "Cs"}) for c in text):
        raise ValueError("Remove unsupported characters from the publishing text")


def check_reel_hashtags(caption):
    if len(re.findall(r"(?<!\w)#\w+", caption)) > 5:
        raise ValueError("Choose up to five Reel hashtags")


def short_title(*candidates):
    """The first usable line, within YouTube's 100-character limit and allowed characters."""
    for candidate in candidates:
        text = "".join(" " if c in "<>" or unicodedata.category(c) in {"Cc", "Cs"} else c for c in str(candidate or ""))
        text = " ".join(text.split())
        while len(text) > 100 or len(text.encode("utf-16-le")) > 200:
            text = text[:-1]
        if text.strip():
            return text.strip()
    raise ValueError("A YouTube title is required")


def typed_title(value):
    """A title that the owner typed for a Short, as YouTube takes it."""
    check_publishing_characters(value)
    title = " ".join(value.split())
    if not title or "\n" in value or len(title.encode("utf-16-le")) > 200:
        raise ValueError("Use a YouTube title of 1 to 100 characters on one line")
    return short_title(title)


class ClipContext(Contract):
    title: str
    hook: str
    transcript: str = Field(default="", max_length=10_000)
    language: Language


class CaptionText(Contract):
    model_config = ConfigDict(frozen=True, revalidate_instances="always")

    title: str = Field(min_length=1, max_length=100)
    description: str
    reel_caption: str = Field(max_length=2200)
    language: Language

    @model_validator(mode="after")
    def provider_limits(self):
        if not self.title.strip() or "\n" in self.title or len(self.description.encode("utf-8")) > 5000:
            raise ValueError("Check the YouTube title and description length")
        for text in (self.title, self.description, self.reel_caption):
            check_publishing_characters(text)
        check_reel_hashtags(self.reel_caption)
        return self


class ApprovedReelCaption(Contract):
    model_config = ConfigDict(frozen=True, revalidate_instances="always")

    reel_caption: str = Field(max_length=2200)
    without_caption: StrictBool
    visibility: Literal["public"]

    @model_validator(mode="after")
    def explicit_blank(self):
        if (self.without_caption and self.reel_caption) or (not self.without_caption and not self.reel_caption.strip()):
            raise ValueError("Enter a Reel caption or explicitly choose to post without one")
        check_publishing_characters(self.reel_caption)
        check_reel_hashtags(self.reel_caption)
        return self


class ApprovedMetadata(Contract):
    model_config = ConfigDict(frozen=True, revalidate_instances="always")

    text: CaptionText
    visibility: Literal["private", "unlisted", "public"]
    made_for_kids: StrictBool
    contains_synthetic_media: StrictBool


def suggest(context: ClipContext, *, enabled=False, hashtags=False, generate=None, fallback=None):
    """No provider or transcript lookup during dispatch. None means owner review is needed."""
    if enabled is not True:
        return None
    try:
        if generate is None:
            body = "\n\n".join(part for part in (context.hook, context.transcript) if part)
            tag = re.search(r"[^\W_]+", context.title)
            suffix = f"\n\n#{tag.group()}" if hashtags is True and tag else ""
            result = CaptionText(title=context.title, description=body + suffix,
                                 reel_caption=(body or context.title) + suffix, language=context.language)
        else:
            result = CaptionText.model_validate(generate(context, hashtags=hashtags is True))
        if result.language != context.language or (hashtags is not True and any(
                re.search(r"(?<!\w)#\w+", text) for text in (result.title, result.description, result.reel_caption))):
            raise ValueError("Suggestion does not match the language or hashtag preference")
        return result
    except Exception:
        # An optional, previously reviewed template still needs exact-text approval.
        if fallback is not None:
            return suggest(context, enabled=True, hashtags=hashtags, generate=lambda *a, **kw: fallback)
        return None

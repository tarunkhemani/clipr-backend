"""Normalize permitted local comments into source-timed marks."""
from dataclasses import dataclass, field
import re
from typing import Annotated, Literal
from unicodedata import normalize
from urllib.parse import parse_qs, urlsplit

from pydantic import ConfigDict, Field, StringConstraints, model_validator

from app.domain.base import Contract
from app.domain.clip_evidence import (
    YOUTUBE_COMMENTS_VERSION, EvidenceFixture, EvidenceSource, FixtureAvailability, TimedObservation, VideoId,
)
from app.domain.timeline import Interval
from app.domain.youtube import youtube_video_id


SECOND_US = 1_000_000
CLUSTER_SECONDS = 8
MAX_CLUSTERS = 4
TIMESTAMP = re.compile(r"(?<![\dA-Za-z_:+−-])\d+(?::\d+)+(?![\dA-Za-z_]|:[^\s])")
LINK_TIME = re.compile(r"(?:(\d{1,10})h)?(?:(\d{1,10})m)?(?:(\d{1,10})s)?", re.IGNORECASE)
URL = re.compile(r"(?:https?://|www\.|(?<![\w./])(?:(?:(?:m|music)\.)?youtube\.com|youtu\.be)/)"
                 r"[^\s<>\"'\[\]{}，。！？]+", re.IGNORECASE)
DATE = re.compile(r"(?<!\d)(?:\d{4}([./-])\d{1,2}\1\d{1,2}|\d{1,2}([./-])\d{1,2}\2\d{2,4})"
                  r"(?!\d)(?:(?:[Tt]|[ ,\t]+)\d{1,2}:\d{2}(?::\d{2})?)?")
CHAPTER_HEADER = re.compile(r"^\s*(?:(?:video )?(?:chapters?|timecodes?|timestamps?)\s*:|"
                            r"0+:00\s*(?:[-–—:]\s*)?(?:intro(?:duction)?|opening|start)\b)", re.IGNORECASE)
CHAPTER_ENTRY = re.compile(r"^\s*(?:[-*•–—]\s*)?[\[(]?\d+(?::\d+)+\b")
PROMO = re.compile(r"\b(?:subscribe to (?:my|our) channel|check out (?:my|our) channel|follow me on|"
                   r"affiliate link|promo code|discount code)\b", re.IGNORECASE)
HUMOR = re.compile(r"\b(?:lol|lmao|ha(?:ha)+|ja(?:ja)+|funny|hilarious|gracioso|graciosa|me dio risa)\b"
                   r"|🤣|😂|笑死|好笑|मज़ेदार|मजेदार|हँसी", re.IGNORECASE)

CommentKey = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


class Comment(Contract):
    model_config = ConfigDict(strict=True)

    comment_id: CommentKey
    author_key: CommentKey
    text: str = Field(max_length=2048)
    video_id: VideoId | None = None


CommentPage = Annotated[list[Comment], Field(max_length=100)]


class CommentFixture(Contract):
    model_config = ConfigDict(strict=True)

    source: EvidenceSource
    adapter_version: Literal[YOUTUBE_COMMENTS_VERSION]
    access: Literal["synthetic", "creator_owned"]
    retention: Literal["job"]
    availability: FixtureAvailability
    pages: list[CommentPage] = Field(max_length=2)

    @model_validator(mode="after")
    def valid_input(self):
        if not self.source.video_id:
            raise ValueError("Comment fixtures require a canonical video ID")
        if self.availability != "available" and any(self.pages):
            raise ValueError("An unavailable comment sample must be empty")
        return self

    def evidence(self, *, prefer_humor=False, start_us=0):
        """`start_us`: where a source that is only a part begins in its video. The comments name times of the whole video."""
        duration_us = self.source.duration_us
        clusters = comment_clusters(self.pages, self.source, prefer_humor=prefer_humor, start_us=start_us)
        observations = [TimedObservation(
            interval=Interval(start_us=cluster.first * SECOND_US - start_us,
                              end_us=min((cluster.last + 1) * SECOND_US - start_us, duration_us)),
            kind="comment_cluster", value=1, unit="mark", precision_us=min(SECOND_US, duration_us),
        ) for cluster in clusters]
        return EvidenceFixture(source=self.source, adapter_version=self.adapter_version, access=self.access,
                               retention=self.retention, availability=self.availability, observations=observations)


def timestamp_seconds(token):
    parts = token.split(":")
    if len(parts) not in {2, 3} or len(parts[0]) > 10:
        return None
    if any(len(part) != 2 or int(part) >= 60 for part in parts[1:]):
        return None
    result = int(parts[0])
    for part in parts[1:]:
        result = result * 60 + int(part)
    return result


def link_reference(token):
    link = token.rstrip(".,;!?:)…")
    if not link.lower().startswith(("http://", "https://")):
        link = f"https://{link}"
    try:
        video_id = youtube_video_id(link)
    except ValueError:
        return None, None
    parsed = urlsplit(link)
    values = [value for component in (parsed.query, parsed.fragment)
              for key, items in parse_qs(component, keep_blank_values=True).items() if key in {"t", "start"}
              for value in items]
    if len(values) != 1:
        return video_id, None
    time = values[0]
    if time.isdecimal() and len(time) <= 10:
        return video_id, int(time)
    if TIMESTAMP.fullmatch(time):
        return video_id, timestamp_seconds(time)
    parts = LINK_TIME.fullmatch(time)
    if parts and time:
        hours, minutes, seconds = (int(part or 0) for part in parts.groups())
        return video_id, hours * 3600 + minutes * 60 + seconds
    return video_id, None


def comment_times(text, video_id):
    if PROMO.search(text):
        return set()
    lines = text.splitlines()
    chapter_rows = sum(bool(CHAPTER_ENTRY.match(entry)) for line in lines for entry in re.split(r"[;|]", line))
    if chapter_rows >= 3 or (CHAPTER_HEADER.match(text) and len(TIMESTAMP.findall(text)) >= 2):
        return set()

    times = set()
    for line in lines:
        links = [link_reference(match.group()) for match in URL.finditer(line)]
        times.update(time for target, time in links if target == video_id and time is not None)
        # A bare time alongside a link to another video has no verified source clock.
        if any(target and target != video_id for target, _ in links):
            continue
        prose = DATE.sub(" ", URL.sub(" ", line))
        times.update(seconds for match in TIMESTAMP.finditer(prose)
                     if (seconds := timestamp_seconds(match.group())) is not None)
    return times


@dataclass
class CommentCluster:
    first: int
    last: int
    authors: dict[str, bool] = field(default_factory=dict)


def comment_clusters(pages, source, *, prefer_humor, start_us=0):
    seen_ids, seen_text = set(), set()
    references = []
    for page in pages:
        for comment in page:
            if comment.video_id not in (None, source.video_id) or comment.comment_id in seen_ids:
                continue
            seen_ids.add(comment.comment_id)
            text = normalize("NFKC", comment.text)
            key = " ".join(text.casefold().split())
            if key in seen_text:
                continue
            seen_text.add(key)
            humor = prefer_humor and bool(HUMOR.search(text))
            references.extend((seconds, comment.author_key, humor) for seconds in comment_times(text, source.video_id)
                              if 0 <= seconds * SECOND_US - start_us < source.duration_us)

    clusters = []
    for seconds, author, humor in sorted(references):
        if not clusters or seconds >= clusters[-1].first + CLUSTER_SECONDS:
            clusters.append(CommentCluster(seconds, seconds))
        cluster = clusters[-1]
        cluster.last = seconds
        cluster.authors[author] = cluster.authors.get(author, False) or humor

    # Distinct authors help decide which neighborhoods to inspect under the request cap.
    # A lone author can nominate one cluster, and their repeated posts count once per cluster.
    prioritized = sorted(clusters, key=lambda cluster: (-len(cluster.authors), -sum(cluster.authors.values()), cluster.first))
    selected, single_authors = [], set()
    for cluster in prioritized:
        if len(cluster.authors) == 1:
            author = next(iter(cluster.authors))
            if author in single_authors:
                continue
            single_authors.add(author)
        selected.append(cluster)
        if len(selected) == MAX_CLUSTERS:
            break
    return sorted(selected, key=lambda cluster: cluster.first)

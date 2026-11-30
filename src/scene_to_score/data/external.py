"""Manifest-backed scenes for C4 out-of-domain evaluation."""

import csv
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import av
import numpy as np
from av.error import FFmpegError

log = logging.getLogger(__name__)


class ClipPaths(Protocol):
    @property
    def clip_id(self) -> str: ...

    def video_path(self, root: Path) -> Path: ...

    def audio_path(self, root: Path) -> Path: ...


class SegmentLike(Protocol):
    @property
    def clip(self) -> ClipPaths: ...

    @property
    def start_s(self) -> float: ...

    @property
    def end_s(self) -> float: ...

    @property
    def segment_id(self) -> str: ...


@dataclass(frozen=True)
class ExternalScene:
    scene_id: str
    movie_id: str
    title: str
    text: str
    video: Path
    audio: Path
    clip_id: str
    start_s: float | None = None


@dataclass(frozen=True)
class ExternalClip(ClipPaths):
    _clip_id: str
    video: Path
    audio: Path

    @property
    def clip_id(self) -> str:
        return self._clip_id

    def video_path(self, root: Path) -> Path:
        return self.video

    def audio_path(self, root: Path) -> Path:
        return self.audio


@dataclass(frozen=True)
class ExternalSegment(SegmentLike):
    _clip: ExternalClip
    _start_s: float
    _end_s: float

    @property
    def clip(self) -> ExternalClip:
        return self._clip

    @property
    def start_s(self) -> float:
        return self._start_s

    @property
    def end_s(self) -> float:
        return self._end_s

    @property
    def segment_id(self) -> str:
        return f"{self.clip.clip_id}@{round(self.start_s * 100)}"


_SLUG = re.compile(r"[^A-Za-z0-9-]+")
_LETTERS = re.compile(r"[^0-9a-z]+")


def _plain(value: str) -> str:
    """Lowercase letters and digits only, so "Star-Wars", "star_wars" and "STAR WARS" match."""
    return _LETTERS.sub("", value.casefold())


def spread_over_films(
    scenes: list["ExternalScene"], n: int, seed: int = 0
) -> list["ExternalScene"]:
    """``n`` scenes taken one film at a time (films in a seeded order), so a small subset still
    covers as many films as possible; within a film, scenes keep their id order."""
    by_film: dict[str, list[ExternalScene]] = {}
    for scene in sorted(scenes, key=lambda item: item.scene_id):
        by_film.setdefault(scene.movie_id, []).append(scene)
    films = sorted(by_film)
    random.Random(seed).shuffle(films)
    chosen: list[ExternalScene] = []
    while len(chosen) < n:
        for film in films:
            if by_film[film] and len(chosen) < n:
                chosen.append(by_film[film].pop(0))
    return sorted(chosen, key=lambda item: item.scene_id)


def _slug(value: str, field: str, path: Path) -> str:
    slug = _SLUG.sub("-", value.strip()).strip("-")
    if not slug:
        raise ValueError(f"{path}: {field} {value!r} cannot form a safe id")
    return slug


def read_manifest(
    path: Path,
    root: Path,
    *,
    dataset: str,
    max_scenes: int | None = None,
    exclude_titles: tuple[str, ...] = (),
) -> list[ExternalScene]:
    """Read ``scene_id,movie_id,video_path,audio_path,text,title,start_s`` rows.

    ``audio_path`` may be empty when the video itself carries the music track. Relative paths
    are resolved from ``root``. A missing ``start_s`` selects the centred segment at extraction.
    """
    if max_scenes is not None and max_scenes < 1:
        raise ValueError(f"max_scenes must be positive or None, got {max_scenes}")
    root = root.resolve()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {"scene_id", "movie_id", "video_path", "text"}
        missing = sorted(required - fields)
        if missing:
            raise KeyError(f"{path}: missing columns {missing}")
        if exclude_titles and "title" not in fields:
            raise KeyError(f"{path}: title is required to exclude {exclude_titles}")
        rows = list(reader)

    excluded = tuple(_plain(value) for value in exclude_titles if _plain(value))
    scenes: list[ExternalScene] = []
    seen: set[str] = set()
    movie_of_slug: dict[str, str] = {}
    prefix = _slug(dataset, "dataset", path)
    for row in rows:
        scene_id = (row.get("scene_id") or "").strip()
        movie_id = (row.get("movie_id") or "").strip()
        text = " ".join((row.get("text") or "").split())
        title = " ".join((row.get("title") or "").split())
        if not scene_id or not movie_id or not text:
            raise ValueError(f"{path}: scene_id, movie_id, and text must be non-empty")
        if any(term in _plain(f"{title} {movie_id}") for term in excluded):
            continue

        scene_slug = _slug(scene_id, "scene_id", path)
        movie_slug = _slug(movie_id, "movie_id", path)
        if movie_of_slug.setdefault(movie_slug, movie_id) != movie_id:
            raise ValueError(
                f"{path}: movie ids {movie_of_slug[movie_slug]!r} and {movie_id!r} both become "
                f"{movie_slug!r}: rename one, or they would count as one film"
            )
        clip_id = f"{prefix}-{movie_slug}_{scene_slug}_0_1000"
        if clip_id in seen:
            raise ValueError(f"{path}: duplicate scene id after normalisation: {scene_id!r}")
        seen.add(clip_id)

        video_value = (row.get("video_path") or "").strip()
        audio_value = (row.get("audio_path") or "").strip() or video_value
        if not video_value:
            raise ValueError(f"{path}: scene {scene_id!r} has no video_path")
        video = (root / video_value).resolve()
        audio = (root / audio_value).resolve()
        raw_start = (row.get("start_s") or "").strip()
        try:
            start_s = None if not raw_start else float(raw_start)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid start_s {raw_start!r} for {scene_id!r}") from exc
        if start_s is not None and (not np.isfinite(start_s) or start_s < 0):
            raise ValueError(f"{path}: start_s must be finite and non-negative for {scene_id!r}")
        scenes.append(
            ExternalScene(scene_id, movie_slug, title, text, video, audio, clip_id, start_s)
        )

    scenes.sort(key=lambda scene: scene.scene_id)
    if not scenes:
        raise ValueError(f"{path}: no scenes remain after filtering")
    if max_scenes is not None:
        if len(scenes) < max_scenes:
            raise ValueError(f"{path}: requested {max_scenes} scenes but found {len(scenes)}")
        scenes = spread_over_films(scenes, max_scenes)
    for scene in scenes:
        if not scene.video.is_file():
            raise FileNotFoundError(
                f"{path}: video for {scene.scene_id!r} does not exist: {scene.video}"
            )
        if not scene.audio.is_file():
            raise FileNotFoundError(
                f"{path}: audio for {scene.scene_id!r} does not exist: {scene.audio}"
            )
    return scenes


def _duration(stream: Any, container: Any) -> float:
    if stream.duration is not None and stream.time_base is not None:
        return float(stream.duration * stream.time_base)
    if container.duration is not None:
        return float(container.duration / av.time_base)
    raise ValueError(f"{container.name}: cannot determine stream duration")


def _mono(frame: Any) -> np.ndarray:
    """One audio frame as mono float32 in [-1, 1], whatever the layout (planar or packed)."""
    raw = frame.to_ndarray()
    values = raw.astype(np.float32)
    if raw.dtype == np.dtype(np.int16):
        values /= 32768
    elif raw.dtype == np.dtype(np.int32):
        values /= 2_147_483_648
    elif raw.dtype == np.dtype(np.uint8):
        values = values / 127.5 - 1.0
    channels = max(1, len(frame.layout.channels))
    if frame.format.is_planar:
        return values.reshape(channels, -1).mean(axis=0)
    return values.reshape(-1, channels).mean(axis=1)


def media_info(
    path: Path, *, start_s: float = 0.0, probe_seconds: float = 1.0
) -> dict[str, float | int | str]:
    """Audio stream metadata, and the RMS and peak of ``probe_seconds`` decoded from ``start_s``.

    Probe the extracted window itself: a track that starts with silence is not a silent track.
    """
    size = path.stat().st_size
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"{path}: no audio stream")
        stream = container.streams.audio[0]
        rate = int(stream.rate or stream.codec_context.sample_rate or 0)
        channels = int(stream.codec_context.channels or 0)
        duration = _duration(stream, container)
        if rate <= 0 or duration <= 0:
            raise ValueError(f"{path}: invalid audio metadata (rate={rate}, duration={duration})")
        if start_s > 0 and stream.time_base is not None:
            container.seek(int(start_s / stream.time_base), stream=stream, backward=True)
        limit = max(1, round(probe_seconds * rate))
        total = 0
        square_sum = 0.0
        peak = 0.0
        for frame in container.decode(stream):
            values = _mono(frame)
            if frame.time is not None and frame.time < start_s:  # before the window
                skip = min(len(values), round((start_s - frame.time) * rate))
                values = values[skip:]
            values = values[: limit - total]
            if not np.isfinite(values).all():
                raise ValueError(f"{path}: non-finite audio samples")
            if len(values):
                square_sum += float(np.square(values, dtype=np.float64).sum())
                peak = max(peak, float(np.abs(values).max()))
                total += len(values)
            if total >= limit:
                break
        if total == 0:
            raise ValueError(f"{path}: audio stream could not be decoded")
        return {
            "path": str(path),
            "bytes": size,
            "duration_s": duration,
            "sample_rate": rate,
            "channels": channels,
            "probe_start_s": start_s,
            "probe_seconds": total / rate,
            "probe_rms": float(np.sqrt(square_sum / total)),
            "probe_peak": peak,
        }


def window(scene: ExternalScene, segment_s: float) -> tuple[float | None, str | None]:
    """Start of the scene's segment, or ``None`` and the reason it cannot hold one."""
    try:
        with av.open(str(scene.video)) as container:
            if not container.streams.video:
                return None, "no video stream"
            video_duration = _duration(container.streams.video[0], container)
        audio = media_info(scene.audio)
    except (ValueError, OSError, FFmpegError) as exc:  # unreadable media: skip it
        return None, f"{type(exc).__name__}: {exc}"
    available = min(video_duration, float(audio["duration_s"]))
    start = scene.start_s if scene.start_s is not None else (available - segment_s) / 2
    if not np.isfinite(available) or start < 0 or start + segment_s > available + 1e-6:
        return None, f"{segment_s:g}s window at {start:g}s exceeds the media ({available:g}s)"
    return start, None


def make_segments(
    scenes: list[ExternalScene], segment_s: float
) -> tuple[list[ExternalSegment], list[ExternalScene], dict[str, str]]:
    """One centred (or explicitly offset) segment per usable scene, with no subsampling.

    A scene too short for a segment, or without a readable track, is skipped instead of
    stopping the whole benchmark. Returns the segments, the scenes they come from (same order)
    and ``scene_id -> reason`` for the skipped ones.
    """
    if segment_s <= 0:
        raise ValueError(f"segment_s must be positive, got {segment_s}")
    segments, kept, skipped = [], [], {}
    for scene in scenes:
        start, reason = window(scene, segment_s)
        if start is None:
            skipped[scene.scene_id] = reason or "unknown"
            log.warning("%s skipped: %s", scene.scene_id, reason)
            continue
        clip = ExternalClip(scene.clip_id, scene.video, scene.audio)
        segments.append(ExternalSegment(clip, start, start + segment_s))
        kept.append(scene)
    if not segments:
        raise ValueError(f"no scene can hold a {segment_s:g}s segment")
    return segments, kept, skipped

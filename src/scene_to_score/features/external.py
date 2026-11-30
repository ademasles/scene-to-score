"""C4: audit and extract manifest-backed out-of-domain scenes."""

import json
import logging
import time
from pathlib import Path
from typing import Any

import av
import hydra
import numpy as np
import torch
import transformers
from omegaconf import DictConfig
from tqdm import tqdm

from scene_to_score.data.external import (
    ExternalScene,
    make_segments,
    media_info,
    read_manifest,
    window,
)
from scene_to_score.features.cache import git_commit, write_features, write_targets
from scene_to_score.features.music import extract as extract_music
from scene_to_score.features.music import load_audio_encoder
from scene_to_score.features.text import (
    load_text_encoder,
    resolve_max_length,
    write_cache,
)
from scene_to_score.features.video import ENCODERS, load_encoder
from scene_to_score.features.video import extract as extract_video
from scene_to_score.seed import pick_device, seed_everything

log = logging.getLogger(__name__)


def _scenes(cfg: DictConfig) -> list[ExternalScene]:
    excluded = tuple(str(term) for term in cfg.exclude_titles)
    return read_manifest(
        Path(cfg.manifest),
        Path(cfg.root),
        dataset=str(cfg.dataset),
        max_scenes=cfg.max_scenes,
        exclude_titles=excluded,
    )


def audit(scenes: list[ExternalScene], segment_s: float) -> dict[str, Any]:
    """Check media streams, sizes, durations and a decoded audio sample before extraction.

    A scene that cannot hold a segment is listed under ``skipped`` with its reason; the
    extraction skips it the same way.
    """
    records = []
    skipped: dict[str, str] = {}
    seen_paths: set[Path] = set()
    total_bytes = 0
    for scene in scenes:
        start, reason = window(scene, segment_s)
        if start is None:
            skipped[scene.scene_id] = reason or "unknown"
            continue
        audio = media_info(scene.audio, start_s=start, probe_seconds=segment_s)
        with av.open(str(scene.video)) as container:
            video_stream = container.streams.video[0]
            width, height = video_stream.width, video_stream.height
        for path in (scene.video, scene.audio):
            if path not in seen_paths:
                total_bytes += path.stat().st_size
                seen_paths.add(path)
        records.append(
            {
                "scene_id": scene.scene_id,
                "movie_id": scene.movie_id,
                "video_path": str(scene.video),
                "video_bytes": scene.video.stat().st_size,
                "video_width": width,
                "video_height": height,
                "start_s": start,
                "audio": audio,
                "audio_is_silent_probe": float(audio["probe_rms"]) < 1e-5,
            }
        )
    return {
        "n_scenes": len(records),
        "n_skipped": len(skipped),
        "n_movies": len({row["movie_id"] for row in records}),
        "total_unique_media_bytes": total_bytes,
        "total_unique_media_gib": total_bytes / 1024**3,
        "segment_s": segment_s,
        "skipped": skipped,
        "scenes": records,
    }


def _extract(cfg: DictConfig, scenes: list[ExternalScene]) -> None:
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; pass device=cpu to extract on the CPU anyway")
    segments, scenes, skipped = make_segments(scenes, float(cfg.segment_s))
    if skipped:
        log.warning("%d scenes skipped (too short or unreadable): %s", len(skipped), skipped)
    features_dir = Path(cfg.features_dir)
    split = str(cfg.split_name)

    video_name = str(cfg.video_encoder)
    if video_name not in ENCODERS:
        raise ValueError(
            f"unknown video encoder {video_name!r}; expected one of {sorted(ENCODERS)}"
        )
    video_encoder = load_encoder(video_name, device, half=cfg.half)
    video_features, video_seconds = extract_video(
        video_encoder,
        Path("."),
        tqdm(segments, desc=f"{cfg.dataset} video", unit="scene"),
        n_frames=cfg.n_frames,
        batch_size=cfg.video_batch_size,
    )
    video_spec = video_encoder.spec
    write_features(
        features_dir / "video" / video_name,
        split,
        video_features,
        {
            "encoder": video_name,
            "model_id": video_spec.model_id,
            "n_frames": cfg.n_frames,
            "frame_sampling": "bin centres over the selected segment",
            "segment_s": cfg.segment_s,
            "external_dataset": cfg.dataset,
            "dtype": str(video_encoder.dtype),
        },
        split_info={
            "seconds_per_scene": video_seconds,
            "device": str(device),
            "complete": cfg.max_scenes is None,
        },
    )
    del video_encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    music_model, audio_extractor = load_audio_encoder(str(cfg.audio_model_id), device)
    ids, targets, audio_seconds = extract_music(
        music_model,
        audio_extractor,
        Path("."),
        tqdm(segments, desc=f"{cfg.dataset} music", unit="scene"),
        batch_size=cfg.audio_batch_size,
    )
    write_targets(
        features_dir / "music" / "clap",
        split,
        ids,
        targets,
        {
            "encoder": "clap",
            "model_id": cfg.audio_model_id,
            "sampling_rate": audio_extractor.sampling_rate,
            "segment_s": cfg.segment_s,
            "external_dataset": cfg.dataset,
            # What the target encodes: "mix" = the full soundtrack (dialogue and effects
            # included), unlike OSSL-v2 whose targets are music tracks.
            "target_audio": cfg.target_audio,
        },
        split_info={
            "seconds_per_scene": audio_seconds,
            "device": str(device),
            "complete": cfg.max_scenes is None,
            "skipped_scenes": skipped,
        },
    )
    del music_model, audio_extractor
    if device.type == "cuda":
        torch.cuda.empty_cache()

    text_model, tokenizer = load_text_encoder(str(cfg.text_model_id), device)
    text_variant = str(cfg.text_variant)
    text_dir = features_dir / "text" / f"clap-{text_variant}"
    texts = [scene.text for scene in scenes]
    text_ids = [segment.clip.clip_id for segment in segments]
    max_length = resolve_max_length(tokenizer, cfg.text_max_length)
    text_start = time.perf_counter()
    stats = write_cache(
        text_model,
        tokenizer,
        texts,
        text_ids,
        text_dir,
        split="movies",
        max_length=max_length,
        batch_size=cfg.text_batch_size,
        keep_tokens=True,
    )
    stats.pop("truncated")
    stats.pop("token_counts")
    with (text_dir / "texts.jsonl").open("w", encoding="utf-8") as handle:
        for scene, segment in zip(scenes, segments, strict=True):
            handle.write(
                json.dumps(
                    {
                        "scene_id": scene.scene_id,
                        "movie_id": scene.movie_id,
                        "title": scene.title,
                        "segment_id": segment.segment_id,
                        "text": scene.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    text_config = getattr(text_model, "config", None)
    (text_dir / "meta.json").write_text(
        json.dumps(
            {
                "variant": text_variant,
                "split": "movies",
                "complete": cfg.max_scenes is None,
                "external_dataset": cfg.dataset,
                "model_id": cfg.text_model_id,
                "commit_hash": getattr(text_config, "_commit_hash", None),
                "text_source": str(cfg.manifest),
                "has_tokens": True,
                "dtype": {"pooled": "float16", "tokens": "float16", "mask": "bool"},
                "seconds_total": time.perf_counter() - text_start,
                "versions": {
                    "transformers": transformers.__version__,
                    "torch": torch.__version__,
                    "numpy": np.__version__,
                },
                "git_commit": git_commit(),
                **stats,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    log.info(
        "%s: extracted %d scenes; features are in %s",
        cfg.dataset,
        len(scenes),
        features_dir,
    )


@hydra.main(version_base=None, config_path="../../../configs", config_name="external")
def main(cfg: DictConfig) -> None:
    scenes = _scenes(cfg)
    if cfg.mode == "audit":
        report = audit(scenes, float(cfg.segment_s))
        if report["skipped"]:
            log.warning("%d scenes cannot be used: %s", report["n_skipped"], report["skipped"])
        audio_rms = [float(row["audio"]["probe_rms"]) for row in report["scenes"]] or [0.0]
        out = Path(cfg.audit_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{cfg.dataset}.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        log.info(
            "%s: %d scenes, %.2f GiB of unique media; audio probe RMS range %.5g-%.5g; report %s",
            cfg.dataset,
            report["n_scenes"],
            report["total_unique_media_gib"],
            min(audio_rms),
            max(audio_rms),
            path,
        )
        return
    if cfg.mode != "extract":
        raise ValueError(f"mode must be 'audit' or 'extract', got {cfg.mode!r}")
    _extract(cfg, scenes)


if __name__ == "__main__":
    main()

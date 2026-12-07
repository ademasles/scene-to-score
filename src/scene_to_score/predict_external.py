"""Apply OSSL-v2 checkpoints to an external feature cache and score its main table.

The models learned from the film's metadata text (genres, year, synopsis), while an external
manifest gives a description of the scene: a different input. So by default a fusion runs on
its mask token and is written under ``video_only``, like a video-only model. ``scene_text=true``
also runs it on the scene descriptions, written under ``scene_text`` and to be read as a
separate experiment. A text-only model has nothing to read here and is refused.
"""

import json
import logging
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from scene_to_score.evaluate import aggregate, evaluate, markdown
from scene_to_score.features.cache import read_features, read_targets
from scene_to_score.predictions import Predictions, prediction_path, save_predictions
from scene_to_score.seed import pick_device
from scene_to_score.train import (
    MASK_TOKEN_FUSIONS,
    TEXT_FUSIONS,
    Split,
    TextBank,
    build,
    clip_of,
    predict_condition,
)

log = logging.getLogger(__name__)


def external_split(
    features_dir: Path,
    video_encoder: str,
    text_variant: str,
    text_input: str,
    *,
    with_text: bool,
) -> Split:
    """Load external video, scene-text, and CLAP target caches without losing scene-level text."""
    video = read_features(features_dir / "video" / video_encoder, "test", mmap=False)
    target_ids, targets = read_targets(features_dir / "music" / "clap", "test")
    target_row = {segment_id: row for row, segment_id in enumerate(target_ids)}
    if set(video.ids) != set(target_ids):
        raise ValueError("external video features and music targets do not cover the same scenes")
    clip_ids = [clip_of(segment_id) for segment_id in video.ids]
    text_bank = None
    if with_text:
        text = read_features(features_dir / "text" / f"clap-{text_variant}", "movies", mmap=False)
        text_row = {clip_id: row for row, clip_id in enumerate(text.ids)}
        missing = sorted(set(clip_ids) - set(text_row))
        if missing:
            raise KeyError(f"external text cache is missing scenes: {missing[:3]}")
        if text_input == "pooled":
            text_tokens = np.asarray(text.pooled)[:, None]
            text_mask = np.ones(text_tokens.shape[:2], dtype=bool)
        elif text_input == "tokens":
            if text.tokens is None or text.mask is None:
                raise ValueError(f"{text_variant}: external text cache has no token features")
            text_tokens, text_mask = np.asarray(text.tokens), np.asarray(text.mask)
        else:
            raise ValueError(f"text_input must be 'tokens' or 'pooled', got {text_input!r}")
        text_bank = TextBank(
            row=text_row,
            tokens=torch.from_numpy(text_tokens),
            mask=torch.from_numpy(text_mask),
        )

    if video.tokens is None or video.mask is None:
        video_tokens = np.asarray(video.pooled)[:, None]
        video_mask = np.ones(video_tokens.shape[:2], dtype=bool)
    else:
        video_tokens, video_mask = np.asarray(video.tokens), np.asarray(video.mask)
    clips = {clip_id: row for row, clip_id in enumerate(dict.fromkeys(clip_ids))}
    return Split(
        ids=video.ids,
        v_tok=torch.from_numpy(video_tokens.astype(np.float32)),
        v_mask=torch.from_numpy(video_mask),
        z=torch.from_numpy(targets[[target_row[item] for item in video.ids]].astype(np.float32)),
        groups=torch.tensor([clips[clip_id] for clip_id in clip_ids]),
        texts=text_bank,
        text_ids=clip_ids if text_bank is not None else None,
    )


def predict_checkpoints(
    *,
    features_dir: Path,
    checkpoint_dir: Path,
    preds_dir: Path,
    methods: list[str],
    seeds: list[int],
    video_encoder: str,
    text_variant: str,
    split_name: str = "test",
    device_name: str = "auto",
    batch_size: int = 128,
    scene_text: bool = False,
) -> list[dict[str, Any]]:
    """Write predictions for every requested checkpoint, preserving its trained condition."""
    if split_name != "test":
        raise ValueError(f"an external cache only has a test split, got {split_name!r}")
    if not methods or not seeds:
        raise ValueError("methods and seeds must both be non-empty")
    device = pick_device(device_name)
    rows = []
    for method in methods:
        for seed in seeds:
            path = checkpoint_dir / method / f"seed{seed}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"checkpoint not found: {path}")
            checkpoint = torch.load(path, map_location=device, weights_only=True)
            cfg = OmegaConf.create(checkpoint["config"])
            if not isinstance(cfg, DictConfig):
                raise TypeError(f"{path}: checkpoint config is not a mapping")
            if cfg.fusion == "text_only":
                raise ValueError(f"{path}: a text-only model cannot be scored on scene captions")
            if cfg.video_encoder != video_encoder:
                raise ValueError(
                    f"{path}: trained with {cfg.video_encoder}, external cache uses {video_encoder}"
                )
            text = external_split(
                features_dir,
                video_encoder,
                text_variant,
                str(cfg.text_input),
                with_text=str(cfg.fusion) in TEXT_FUSIONS,
            )
            model = build(
                cfg,
                text.v_tok.shape[-1],
                None if text.texts is None else text.texts.d_text,
            ).to(device)
            model.load_state_dict(checkpoint["state_dict"])
            # (condition written, condition asked of the model)
            runs = [("video_only", "video_only")]
            if scene_text and cfg.fusion in MASK_TOKEN_FUSIONS:
                runs.append(("scene_text", "both"))
            for written, asked in runs:
                z_hat = predict_condition(model, text, device, batch_size, asked, cfg.fusion)
                out = prediction_path(preds_dir, method, seed, split_name, written)
                save_predictions(out, Predictions(text.ids, z_hat.numpy().astype(np.float32)))
                rows.append(
                    {"method": method, "seed": seed, "condition": written, "path": str(out)}
                )
                log.info("%s seed %d: wrote %s", method, seed, out)
            del model, text
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return rows


@hydra.main(version_base=None, config_path="../../configs", config_name="predict_external")
def main(cfg: DictConfig) -> None:
    if not cfg.confirm_test:
        raise ValueError(
            "an external benchmark is a test set, scored once with frozen settings: "
            "add confirm_test=true"
        )
    methods = [str(method) for method in cfg.methods]
    seeds = [int(seed) for seed in cfg.seeds]
    features_dir = Path(cfg.features_dir)
    preds_dir = Path(cfg.preds_dir)
    prediction_rows = predict_checkpoints(
        features_dir=features_dir,
        checkpoint_dir=Path(cfg.checkpoint_dir),
        preds_dir=preds_dir,
        methods=methods,
        seeds=seeds,
        video_encoder=str(cfg.video_encoder),
        text_variant=str(cfg.text_variant),
        split_name=str(cfg.split),
        device_name=str(cfg.device),
        batch_size=int(cfg.batch_size),
        scene_text=bool(cfg.scene_text),
    )
    rows, _ = evaluate(preds_dir, features_dir, str(cfg.split), methods)
    rows = [row for row in rows if row["seed"] in seeds]  # older seeds left in preds_dir
    table = aggregate(rows)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((features_dir / "music" / "clap" / "meta.json").read_text())
    title = f"{cfg.dataset} (targets: {meta.get('target_audio', 'unknown')} audio)"
    (out / f"{cfg.split}.md").write_text(markdown(table, title))
    (out / f"{cfg.split}.json").write_text(
        json.dumps({"predictions": prediction_rows, "files": rows, "table": table}, indent=2) + "\n"
    )
    print(markdown(table, title))


if __name__ == "__main__":
    main()

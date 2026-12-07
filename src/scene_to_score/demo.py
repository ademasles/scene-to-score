"""End-to-end demo: an unseen video in, the same video with generated music out.

The video is cut into ``segment_s`` windows (the last one is moved back so that it ends with the
video); each window is encoded by the frozen video encoder, the trained predictor maps it to a
CLAP vector, and MusicLDM turns each vector into the music of its stretch of the video. The pieces
are joined with a short crossfade and muxed over the picture with ffmpeg (the original sound track
is dropped). The predictor sees the picture only: a video + text fusion runs on its mask token.
With ``retrieve_k > 0`` the real training music closest to each prediction is also cut out, as a
reference to listen to.
"""

import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, cast

import av
import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from scene_to_score.audio import load_audio, write_wav
from scene_to_score.data.ossl import parse_clip_id
from scene_to_score.features.cache import read_targets
from scene_to_score.features.video import VideoEncoder, load_encoder, sample_frames
from scene_to_score.generation import empty_text_embedding, generate, load_pipeline
from scene_to_score.seed import pick_device, seed_everything
from scene_to_score.train import MASK_TOKEN_FUSIONS, Predictor, build

log = logging.getLogger(__name__)

# MusicLDM's vocoder needs a few seconds; shorter pieces are generated longer and trimmed.
MIN_GENERATE_S = 2.5
# A shorter rest (a 10.01 s video) gets no window of its own: the last piece of music covers it.
MIN_TAIL_S = 1.0


def video_duration(path: Path) -> float:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.duration is not None and stream.time_base is not None:
            return float(stream.duration * stream.time_base)
        if container.duration is not None:
            return container.duration / av.time_base
    raise ValueError(f"{path}: unknown duration")


def windows(
    duration_s: float, segment_s: float, min_tail_s: float = 0.0
) -> list[tuple[float, float]]:
    """Windows of ``segment_s`` covering the video; the last ends with it (it may overlap).

    A video shorter than one window gives a single, shorter window. A rest shorter than
    ``min_tail_s`` adds no window: the last one moves instead, which leaves a gap that short
    before it.
    """
    if duration_s <= 0:
        raise ValueError("empty video")
    if duration_s <= segment_s:
        return [(0.0, duration_s)]
    n = max(1, int(np.ceil((duration_s - min_tail_s) / segment_s - 1e-6)))
    starts = [i * segment_s for i in range(n - 1)] + [duration_s - segment_s]
    return [(start, start + segment_s) for start in starts]


def window_frames(path: Path, window: tuple[float, float], n_frames: int) -> np.ndarray:
    start, end = window
    step = (end - start) / n_frames
    return sample_frames(path, [start + (i + 0.5) * step for i in range(n_frames)])


@torch.no_grad()
def encode_windows(
    encoder: VideoEncoder, path: Path, spans: list[tuple[float, float]], n_frames: int
) -> torch.Tensor:
    """Video tokens of each window (W x L x d), as in the feature cache."""
    return torch.cat([encoder([window_frames(path, w, n_frames)]) for w in spans]).float()


@torch.no_grad()
def predict(model: Predictor, tokens: torch.Tensor, device: torch.device) -> torch.Tensor:
    """One unit-norm CLAP vector per window (W x 512); hypothesis 0 if the head has several."""
    mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=device)
    model.eval()
    null = getattr(model.fusion, "null_text", None)
    if null is None:
        z = model(tokens.to(device), mask)
    else:  # a video + text fusion: the demo has no film text, so it runs on the mask token
        t_tok = tokens.new_zeros(tokens.shape[0], 1, null.token.shape[0]).to(device)
        t_mask = torch.ones(tokens.shape[0], 1, dtype=torch.bool, device=device)
        z = model(tokens.to(device), mask, t_tok, t_mask, text_missing=True)
    if z.ndim == 3:
        z = z[:, 0]
    return torch.nn.functional.normalize(z.float(), dim=-1)


def audio_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Back-to-back stretches of the sound track, one per window.

    The windows the predictor sees always last ``segment_s`` (the last one is moved back to end
    with the video), but the music is laid end to end: the last window only fills what is left.
    """
    starts = [start for start, _ in spans[:-1]] + [spans[-2][1] if len(spans) > 1 else 0.0]
    ends = [start for start in starts[1:]] + [spans[-1][1]]
    return list(zip(starts, ends, strict=True))


def join(
    pieces: list[np.ndarray], spans: list[tuple[float, float]], rate: int, fade_s: float
) -> np.ndarray:
    """Lay the pieces end to end on ``spans`` with an equal-power crossfade at each boundary.

    Every piece but the last must run ``fade_s`` past its span: that tail fades out while the
    next piece fades in, so the sum keeps its level and nothing is cut.
    """
    total = round(spans[-1][1] * rate)
    fade = round(fade_s * rate)
    if len(spans) > 1 and round((spans[-1][1] - spans[-1][0]) * rate) < fade:
        raise ValueError(f"the last stretch {spans[-1]} is shorter than the {fade_s:g} s crossfade")
    out = np.zeros(total, dtype=np.float32)
    ramp = np.sin(np.linspace(0, np.pi / 2, fade, endpoint=False, dtype=np.float32))
    for w, (piece, (start, end)) in enumerate(zip(pieces, spans, strict=True)):
        a, n = round(start * rate), round((end - start) * rate)
        last = w == len(pieces) - 1
        need = n if last else n + fade
        if len(piece) < need:
            raise ValueError(f"piece {w} has {len(piece)} samples, needs {need}")
        chunk = piece[: min(need, total - a)].astype(np.float32).copy()
        if w > 0 and fade:
            chunk[:fade] *= ramp
        if not last and fade:
            chunk[n : n + fade] *= ramp[::-1].copy()
        out[a : a + len(chunk)] += chunk
    return out


def nearest_training_music(
    z: torch.Tensor, target_dir: Path, k: int
) -> list[list[tuple[str, float]]]:
    """The ``k`` training segments whose CLAP vector is closest to each prediction."""
    ids, bank = read_targets(target_dir, "train")
    sims = z.cpu().float() @ torch.from_numpy(bank).float().T
    top = sims.topk(k, dim=1)
    return [
        [(ids[int(j)], float(s)) for s, j in zip(row_s, row_j, strict=True)]
        for row_s, row_j in zip(top.values, top.indices, strict=True)
    ]


def cut_segment(ossl_dir: Path, segment_id: str, segment_s: float) -> tuple[np.ndarray, int]:
    clip_id, start_cs = segment_id.split("@")
    clip = parse_clip_id(clip_id, "train")
    return load_audio(clip.audio_path(ossl_dir), int(start_cs) / 100, segment_s)


def mux(video: Path, music: Path, out: Path) -> bool:
    """Replace the sound of ``video`` by ``music``, keeping every frame; False without ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        log.warning("ffmpeg not found: only the wav file is written")
        return False
    subprocess.run(
        [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-i", str(video), "-i", str(music),
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", str(out)],
        check=True,
    )  # fmt: skip
    return True


def read_checkpoint(checkpoint: Path) -> tuple[dict[str, torch.Tensor], DictConfig]:
    """Weights and training config; refuses a model the demo cannot run."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "config" not in state:
        raise ValueError(f"{checkpoint} has no config: retrain with the current train.py")
    cfg = cast(DictConfig, OmegaConf.create(state["config"]))
    cfg.setdefault("fusion_dropout", 0.0)  # checkpoints written before #14
    if cfg.fusion == "text_only":
        raise ValueError(f"{checkpoint} is a text-only model: the demo needs one that reads video")
    return state["state_dict"], cfg


def load_predictor(
    checkpoint: Path, d_video: int, device: torch.device
) -> tuple[Predictor, DictConfig]:
    weights, cfg = read_checkpoint(checkpoint)
    d_text = None
    if cfg.fusion in MASK_TOKEN_FUSIONS:
        d_text = int(weights["fusion.null_text.token"].shape[0])
    model = build(cfg, d_video, d_text)
    model.load_state_dict(weights)
    return model.to(device).eval(), cfg


def run(cfg: DictConfig, out_dir: Path) -> dict[str, Any]:
    """Score ``cfg.input`` into ``out_dir``; returns what is written to ``demo.json``."""
    seed_everything(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    video = Path(cfg.input)
    device = pick_device(cfg.device)
    duration = video_duration(video)
    segment_s = float(cfg.data.segment_s)
    min_tail_s = min(max(MIN_TAIL_S, float(cfg.crossfade_s)), segment_s / 2)
    spans = windows(duration, segment_s, min_tail_s)
    log.info("%s: %.1f s, %d windows", video, duration, len(spans))

    _, train_cfg = read_checkpoint(Path(cfg.checkpoint))  # refused before the GPU work
    encoder_name = str(train_cfg.video_encoder)
    encoder = load_encoder(encoder_name, device, half=cfg.half)
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    tokens = encode_windows(encoder, video, spans, cfg.n_frames)
    timings["encode_s"] = time.perf_counter() - t0
    model, _ = load_predictor(Path(cfg.checkpoint), tokens.shape[-1], device)
    z = predict(model, tokens, device)
    timings["encode_and_predict_s"] = time.perf_counter() - t0
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    np.save(out_dir / "z.npy", z.cpu().numpy())

    report: dict[str, Any] = {
        "input": str(video),
        "duration_s": duration,
        "windows": spans,
        "checkpoint": str(cfg.checkpoint),
        "method": train_cfg.method,
        "video_encoder": encoder_name,
    }
    if cfg.retrieve_k > 0:
        target_dir = Path(cfg.paths.features_dir) / "music" / "clap"
        nearest = nearest_training_music(z, target_dir, cfg.retrieve_k)
        report["nearest_training_music"] = nearest
        for w, row in enumerate(nearest):
            samples, rate = cut_segment(Path(cfg.paths.ossl_dir), row[0][0], cfg.data.segment_s)
            write_wav(out_dir / f"nearest_{w:02d}.wav", samples, rate)

    pipe = load_pipeline(cfg.model_id, device, half=cfg.half)
    negative = empty_text_embedding(pipe.text_encoder, pipe.tokenizer)
    rate = pipe.vocoder.config.sampling_rate
    t0 = time.perf_counter()
    sound = audio_spans(spans)
    pieces = [
        generate(pipe, z[w : w + 1], negative,
                 seconds=max(MIN_GENERATE_S, end - start + cfg.crossfade_s),
                 steps=cfg.steps, guidance=cfg.guidance, seed=cfg.seed + w)[0]
        for w, (start, end) in enumerate(sound)
    ]  # fmt: skip
    timings["generate_s"] = time.perf_counter() - t0
    report["timings"] = timings
    music = join(pieces, sound, rate, cfg.crossfade_s)
    write_wav(out_dir / "music.wav", music, rate)
    if mux(video, out_dir / "music.wav", out_dir / f"{video.stem}_scored.mp4"):
        report["output"] = str(out_dir / f"{video.stem}_scored.mp4")
    (out_dir / "demo.json").write_text(json.dumps(report, indent=2) + "\n")
    log.info("done: %s", out_dir)
    return report


@hydra.main(version_base=None, config_path="../../configs", config_name="demo")
def main(cfg: DictConfig) -> None:
    run(cfg, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()

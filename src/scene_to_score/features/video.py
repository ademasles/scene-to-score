"""Frozen video encoders: DINOv2 frame by frame, and V-JEPA 2 on the whole segment.

Both see the same ``n_frames`` frames per 10 s segment, taken at the centres of equal time
bins, so that the comparison is about the encoder and not about what it sees. Stored tokens:

- DINOv2: one token per frame (the layer-normed CLS, ``pooler_output``), T x d;
- V-JEPA 2: patch tokens averaged over space, one per tubelet, T / tubelet_size x d; with
  ``grid`` > 1, averaged over a grid x grid partition of the image instead, so each tubelet keeps
  grid² tokens (time outermost).

Two controls change the frames, not the encoder: ``frame_order=shuffled`` permutes the frames of
each segment, ``frame_order=frozen`` repeats its middle frame.

``pooled`` is the mean of the tokens. The audio track of the video is never read: the music
would leak into the input.

Preprocessing is done here in torch (resize the short side, centre crop, ImageNet
normalisation) rather than by the Hugging Face processors, because the V-JEPA 2 one needs
torchvision. Sizes follow those processors: 256 then 224 for DINOv2, 292 then 256 for V-JEPA 2.
"""

import logging
import shutil
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Literal

import av
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn
from tqdm import tqdm
from transformers import VJEPA2Model

from scene_to_score.data.external import SegmentLike
from scene_to_score.data.ossl import Clip, Segment, segment_clip, subset
from scene_to_score.features.cache import Features, write_features
from scene_to_score.seed import pick_device

log = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

Kind = Literal["dinov2", "vjepa2"]


@dataclass(frozen=True)
class EncoderSpec:
    model_id: str
    kind: Kind
    resize: int
    crop: int


ENCODERS = {
    "dinov2-large": EncoderSpec("facebook/dinov2-large", "dinov2", resize=256, crop=224),
    "vjepa2-large": EncoderSpec("facebook/vjepa2-vitl-fpc64-256", "vjepa2", resize=292, crop=256),
}


def frame_times(segment: SegmentLike, n_frames: int) -> list[float]:
    """Clip-relative times (s) of the ``n_frames`` frames of a segment, at bin centres."""
    step = (segment.end_s - segment.start_s) / n_frames
    return [segment.start_s + (i + 0.5) * step for i in range(n_frames)]


def sample_frames(path: Path, times: Sequence[float], *, gray: bool = False) -> np.ndarray:
    """RGB frames (len(times) x H x W x 3, uint8) nearest to each time, in one decoding pass.

    ``times`` must be sorted. With ``gray`` the frames are converted to luma and repeated over
    the three channels (the colour ablation).
    """
    if list(times) != sorted(times):
        raise ValueError("times must be sorted")
    picked: list[np.ndarray] = []
    previous: tuple[float, av.VideoFrame] | None = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            while len(picked) < len(times) and frame.time >= times[len(picked)]:
                target = times[len(picked)]
                nearest = frame
                if previous is not None and target - previous[0] < frame.time - target:
                    nearest = previous[1]
                picked.append(_to_rgb(nearest, gray))
            if len(picked) == len(times):
                break
            previous = (frame.time, frame)
        if len(picked) < len(times) and previous is not None:
            # times past the last frame (rounding at the clip end): repeat the last frame
            if times[-1] - previous[0] > 0.5:
                raise ValueError(f"{path}: no frame near {times[len(picked)]:.2f} s")
            picked += [_to_rgb(previous[1], gray)] * (len(times) - len(picked))
    if len(picked) != len(times):
        raise ValueError(f"{path}: decoded {len(picked)} of {len(times)} frames")
    return np.stack(picked)


def _to_rgb(frame: av.VideoFrame, gray: bool) -> np.ndarray:
    if gray:
        luma = frame.to_ndarray(format="gray")
        return np.repeat(luma[..., None], 3, axis=-1)
    return frame.to_ndarray(format="rgb24")


def preprocess(frames: torch.Tensor, resize: int, crop: int) -> torch.Tensor:
    """uint8 (..., H, W, 3) to normalised float (..., 3, crop, crop)."""
    lead = frames.shape[:-3]
    x = frames.reshape(-1, *frames.shape[-3:]).permute(0, 3, 1, 2).float() / 255.0
    h, w = x.shape[-2:]
    scale = resize / min(h, w)
    size = (max(crop, round(h * scale)), max(crop, round(w * scale)))
    x = F.interpolate(x, size=size, mode="bicubic", antialias=True, align_corners=False)
    top, left = (size[0] - crop) // 2, (size[1] - crop) // 2
    x = x[..., top : top + crop, left : left + crop].clamp(0.0, 1.0)
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x - mean) / std).reshape(*lead, 3, crop, crop)


class VideoEncoder:
    """Turns B frame stacks (each T x H x W x 3, uint8) into tokens (B x T' x d).

    Each stack is resized on its own, so clips of different resolutions can share a batch.
    """

    def __init__(
        self, model: nn.Module, spec: EncoderSpec, device: torch.device, grid: int = 1
    ) -> None:
        self.model = model.eval().to(device)
        self.spec = spec
        self.grid = grid
        self.patch_size = int(getattr(getattr(model, "config", None), "patch_size", 16))
        if grid > 1 and spec.kind != "vjepa2":
            raise ValueError("a spatial grid is only kept for V-JEPA 2 patch tokens")
        if (spec.crop // self.patch_size) % grid:
            raise ValueError(
                f"{spec.crop // self.patch_size} patches per side: not divisible by {grid}"
            )
        self.device = device
        self.dtype = next(model.parameters()).dtype
        self.tubelet_size = int(getattr(getattr(model, "config", None), "tubelet_size", 1))

    @torch.inference_mode()
    def __call__(self, frames: Sequence[np.ndarray] | np.ndarray) -> torch.Tensor:
        x = torch.stack(
            [
                preprocess(torch.from_numpy(f).to(self.device), self.spec.resize, self.spec.crop)
                for f in frames
            ]
        ).to(self.dtype)
        b, t = x.shape[:2]
        if self.spec.kind == "dinov2":
            out = self.model(pixel_values=x.flatten(0, 1))
            return out.pooler_output.reshape(b, t, -1).float()
        if not isinstance(self.model, VJEPA2Model):
            raise TypeError(f"expected VJEPA2Model, got {type(self.model).__name__}")
        tokens = self.model.get_vision_features(x)  # B x (T' S) x d, time outermost
        return pool_tubelets(
            tokens, b, t // self.tubelet_size, self.spec.crop // self.patch_size, self.grid
        ).float()


def pool_tubelets(
    tokens: torch.Tensor, batch: int, tubelets: int, side: int, grid: int = 1
) -> torch.Tensor:
    """B x (T' side²) x d patch tokens to B x (T' grid²) x d: mean over each grid cell."""
    d = tokens.shape[-1]
    x = tokens.reshape(batch, tubelets, grid, side // grid, grid, side // grid, d)
    return x.mean(dim=(3, 5)).reshape(batch, tubelets * grid * grid, d)


def order_frames(frames: np.ndarray, order: str, rng: np.random.Generator) -> np.ndarray:
    """The frames of one segment in order, shuffled, or frozen on the middle one."""
    if order == "ordered":
        return frames
    if order == "shuffled":
        return frames[rng.permutation(len(frames))]
    if order == "frozen":
        return np.repeat(frames[len(frames) // 2][None], len(frames), axis=0)
    raise ValueError(f"frame_order must be ordered, shuffled or frozen, got {order!r}")


def load_encoder(name: str, device: torch.device, half: bool = True, grid: int = 1) -> VideoEncoder:
    from transformers import AutoModel

    spec = ENCODERS[name]
    dtype = torch.float16 if half and device.type == "cuda" else torch.float32
    return VideoEncoder(AutoModel.from_pretrained(spec.model_id, dtype=dtype), spec, device, grid)


def extract(
    encoder: VideoEncoder,
    root: Path,
    segments: Iterable[SegmentLike],
    *,
    n_frames: int,
    batch_size: int,
    gray: bool = False,
    frame_order: str = "ordered",
    seed: int | Sequence[int] = 0,
) -> tuple[Features, float]:
    """Encode every segment; returns the features and the seconds spent per segment.

    Segments are grouped by clip so that each video is decoded once.
    """
    ids: list[str] = []
    tokens: list[np.ndarray] = []
    batch: list[np.ndarray] = []
    start = time.perf_counter()
    rng = np.random.default_rng(seed)

    def flush() -> None:
        if batch:
            # float16 as soon as possible: dense frames or a grid multiply the tokens
            tokens.append(encoder(batch).cpu().numpy().astype(np.float16))
            batch.clear()

    for clip_id, group in groupby(segments, key=lambda s: s.clip.clip_id):
        clip_segments = list(group)
        times = np.array([t for s in clip_segments for t in frame_times(s, n_frames)])
        # overlapping segments (hop < length) share times: decode each time once
        unique, index = np.unique(times, return_inverse=True)
        frames = sample_frames(clip_segments[0].clip.video_path(root), unique.tolist(), gray=gray)
        frames = frames[index]
        for i, segment in enumerate(clip_segments):
            batch.append(order_frames(frames[i * n_frames : (i + 1) * n_frames], frame_order, rng))
            ids.append(segment.segment_id)
            if len(batch) == batch_size:
                flush()
        log.debug("%s: %d segments", clip_id, len(clip_segments))
    flush()
    if not ids:
        raise ValueError("no segments to encode")
    seconds = (time.perf_counter() - start) / len(ids)
    stacked = np.concatenate(tokens)
    features = Features(
        ids=ids,
        pooled=stacked.mean(1, dtype=np.float32),
        tokens=stacked,
        mask=np.ones(stacked.shape[:2], dtype=bool),
    )
    return features, seconds


def chunks(segments: Sequence[SegmentLike], size: int) -> list[list[SegmentLike]]:
    """Runs of whole clips with at least ``size`` segments each (the last one may be shorter)."""
    out: list[list[SegmentLike]] = []
    current: list[SegmentLike] = []
    for _, group in groupby(segments, key=lambda s: s.clip.clip_id):
        current.extend(group)
        if len(current) >= size:
            out.append(current)
            current = []
    if current:
        out.append(current)
    return out


def extract_resumable(
    encoder: VideoEncoder,
    root: Path,
    segments: Sequence[SegmentLike],
    parts_dir: Path,
    *,
    chunk_segments: int,
    n_frames: int,
    batch_size: int,
    gray: bool = False,
    frame_order: str = "ordered",
    seed: int = 0,
    desc: str = "",
) -> tuple[Features, float | None]:
    """``extract`` chunk by chunk, each chunk saved to ``parts_dir`` as soon as it is encoded.

    A killed run restarted with the same arguments loads the saved chunks and encodes only the
    rest. Chunk k shuffles its frames with the seed ``[seed, k]``, so a resumed run gives the same
    features as an uninterrupted one. Returns the seconds per newly encoded segment, or None when
    every chunk was already saved.
    """
    parts_dir.mkdir(parents=True, exist_ok=True)
    bar = tqdm(total=len(segments), desc=desc, unit="seg")

    def counted(chunk: list[SegmentLike]) -> Iterator[SegmentLike]:
        for segment in chunk:
            yield segment
            bar.update(1)

    ids: list[str] = []
    tokens: list[np.ndarray] = []
    seconds, encoded = 0.0, 0
    for k, chunk in enumerate(chunks(segments, chunk_segments)):
        path = parts_dir / f"part{k:05d}.npz"
        expected = [s.segment_id for s in chunk]
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if saved["ids"].tolist() == expected:
                    ids.extend(expected)
                    tokens.append(saved["tokens"])
                    bar.update(len(expected))
                    continue
            log.warning("%s holds other segments: encoding it again", path)
        part, per_segment = extract(
            encoder,
            root,
            counted(chunk),
            n_frames=n_frames,
            batch_size=batch_size,
            gray=gray,
            frame_order=frame_order,
            seed=[seed, k],
        )
        assert part.tokens is not None
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, ids=np.array(part.ids), tokens=part.tokens)
        tmp.replace(path)  # a chunk on disk is always complete
        ids.extend(part.ids)
        tokens.append(part.tokens)
        seconds += per_segment * len(part.ids)
        encoded += len(part.ids)
        log.info("saved %s (%d segments)", path, len(part.ids))
    bar.close()
    if not ids:
        raise ValueError("no segments to encode")
    stacked = np.concatenate(tokens)
    features = Features(
        ids=ids,
        pooled=stacked.mean(1, dtype=np.float32),
        tokens=stacked,
        mask=np.ones(stacked.shape[:2], dtype=bool),
    )
    return features, (seconds / encoded if encoded else None)


def cache_name(encoder: str, n_frames: int, frame_order: str, grid: int, gray: bool) -> str:
    """Cache folder of a variant: the plain encoder name for the default 16 ordered frames."""
    parts = [encoder]
    if n_frames != 16:
        parts.append(f"{n_frames}f")
    if frame_order != "ordered":
        parts.append(frame_order)
    if grid > 1:
        parts.append(f"grid{grid}")
    if gray:
        parts.append("gray")
    return "-".join(parts)


def segments_of(clips: Iterable[Clip], segment_s: float, hop_s: float) -> list[Segment]:
    return [s for clip in clips for s in segment_clip(clip, segment_s, hop_s)]


@hydra.main(version_base=None, config_path="../../../configs", config_name="extract_video")
def main(cfg: DictConfig) -> None:
    root = Path(cfg.paths.ossl_dir)
    clips = subset(
        root,
        {"train": cfg.data.n_train_movies, "test": cfg.data.n_test_movies},
        cfg.data.subset_seed,
        splits=cfg.splits,
    )
    device = pick_device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; pass device=cpu to extract on the CPU anyway")
    log.info("encoding with %s on %s", cfg.encoder, device)
    encoder = load_encoder(cfg.encoder, device, half=cfg.half, grid=cfg.grid)
    name = cache_name(cfg.encoder, cfg.n_frames, cfg.frame_order, cfg.grid, cfg.gray)
    out_dir = Path(cfg.paths.features_dir) / "video" / name
    spec = encoder.spec
    meta = {
        "encoder": cfg.encoder,
        "model_id": spec.model_id,
        "n_frames": cfg.n_frames,
        "frame_sampling": "bin centres over each segment",
        "segment_s": cfg.data.segment_s,
        "hop_s": cfg.data.hop_s,
        "resize": spec.resize,
        "crop": spec.crop,
        "gray": cfg.gray,
        "frame_order": cfg.frame_order,
        "grid": cfg.grid,
        "dtype": str(encoder.dtype),
    }
    for split, split_clips in clips.items():
        segments = segments_of(split_clips, cfg.data.segment_s, cfg.data.hop_s)
        if cfg.max_segments is not None:
            segments = segments[: cfg.max_segments]
        parts_dir = out_dir / f".parts-{split}"
        features, seconds = extract_resumable(
            encoder,
            root,
            segments,
            parts_dir,
            chunk_segments=cfg.chunk_segments,
            n_frames=cfg.n_frames,
            batch_size=cfg.batch_size,
            gray=cfg.gray,
            frame_order=cfg.frame_order,
            desc=f"{name} {split}",
        )
        info = {
            "seconds_per_segment": seconds,
            "device": str(device),
            "partial": cfg.max_segments is not None,
        }
        write_features(out_dir, split, features, meta, split_info=info)
        shutil.rmtree(parts_dir)
        log.info(
            "%s %s: %d segments, tokens %s, %s s/segment",
            name,
            split,
            len(features.ids),
            None if features.tokens is None else features.tokens.shape[1:],
            seconds,
        )


if __name__ == "__main__":
    main()

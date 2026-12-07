"""Train a fusion + head on cached features and write predictions.

Run with ``just train``. Fusions: ``video_mean`` (masked mean of the video tokens, the original
VideoOnly reference), ``video_attn`` (attentive probe over them) and, from ``fusion.py``,
``video_only``, ``text_only``, ``mid`` and ``cross_attn``. The text comes from the film-level
cache ``text/clap-<text_variant>/`` (split ``movies``); a segment uses the text of its movie.

Conditions: ``both`` is the real text, ``video_only`` forces the mask token,
``text_shuffled`` gives every movie the text of another movie of the same split (the same swap
for every training seed). ``condition=auto`` names the condition from the inputs the model reads.
``extra_conditions`` writes more prediction files from the same trained model. Conditions that
do not fit the model are refused before training.
"""

import copy
import logging
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from scene_to_score import fusion as fusion_lib
from scene_to_score.features.cache import read_features, read_targets
from scene_to_score.heads import Head
from scene_to_score.losses import InfoNCE, cosine_loss
from scene_to_score.metrics import recall_at_k as _recall_at_k
from scene_to_score.predictions import Predictions, prediction_path, save_predictions
from scene_to_score.seed import pick_device, seed_everything

log = logging.getLogger(__name__)


def clip_of(segment_id: str) -> str:
    return segment_id.split("@", 1)[0]


def movie_of(segment_id: str) -> str:
    return segment_id.split("_", 1)[0]


def evaluation_rows(ids: Sequence[str]) -> np.ndarray:
    """Row of the middle segment of each clip (same rule as ``ossl.evaluation_segment``)."""
    by_clip: dict[str, list[tuple[int, int]]] = {}
    for row, segment_id in enumerate(ids):
        by_clip.setdefault(clip_of(segment_id), []).append((int(segment_id.rsplit("@", 1)[1]), row))
    rows = [sorted(starts)[len(starts) // 2][1] for starts in by_clip.values()]
    return np.array(sorted(rows))


def val_movies(path: Path, train_movies: Sequence[str], fraction: float = 0.1) -> set[str]:
    """Movies held out for validation: the committed list if any, else 10 % drawn with seed 0."""
    if path.exists():
        return set(path.read_text().split())
    movies = sorted(set(train_movies))
    log.warning("%s is missing: drawing %.0f %% of the train movies", path, 100 * fraction)
    return set(random.Random(0).sample(movies, max(1, round(fraction * len(movies)))))


class VideoMeanPool(nn.Module):
    """VideoOnly stand-in with the Fusion interface: masked mean of the video tokens."""

    def __init__(self, d_video: int, d_h: int = 1024) -> None:
        super().__init__()
        self.d_h = d_h
        self.proj = nn.Sequential(nn.LayerNorm(d_video), nn.Linear(d_video, d_h), nn.GELU())

    def forward(
        self,
        v_tok: torch.Tensor,
        v_mask: torch.Tensor,
        t_tok: torch.Tensor | None = None,
        t_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weights = v_mask.unsqueeze(-1).to(v_tok.dtype)
        pooled = (v_tok * weights).sum(1) / weights.sum(1).clamp(min=1.0)
        return self.proj(pooled)


class VideoAttnPool(nn.Module):
    """Attentive probe over the video tokens: one learned query, learned token positions.

    The tokens are normalised and projected to ``d_model``; a position embedding per token index
    (time step, or time step and grid cell) keeps their order, which the mean discards. The
    query attends over the real tokens only, and the result is projected to ``d_h``.
    """

    def __init__(
        self, d_video: int, d_h: int = 1024, d_model: int = 256, n_heads: int = 4, max_len: int = 64
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.max_len = max_len
        self.proj = nn.Sequential(nn.LayerNorm(d_video), nn.Linear(d_video, d_model))
        self.position = nn.Parameter(torch.zeros(max_len, d_model))
        self.query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_h), nn.GELU())

    def forward(
        self,
        v_tok: torch.Tensor,
        v_mask: torch.Tensor,
        t_tok: torch.Tensor | None = None,
        t_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        length = v_tok.shape[1]
        if length > self.max_len:
            raise ValueError(f"{length} video tokens, the probe holds at most {self.max_len}")
        x = self.proj(v_tok) + self.position[:length]
        query = self.query.expand(len(x), -1, -1)
        pooled, _ = self.attn(query, x, x, key_padding_mask=~v_mask, need_weights=False)
        return self.out(pooled.squeeze(1))


FUSIONS: dict[str, Callable[..., nn.Module]] = {
    "video_mean": VideoMeanPool,
    "video_attn": VideoAttnPool,
}
# Fusions that read the text, and those that have a learned mask token (modality dropout).
TEXT_FUSIONS = ("text_only", "mid", "cross_attn", "early")
MASK_TOKEN_FUSIONS = ("mid", "cross_attn", "early")  # "early": earlier name of "mid"
CONDITIONS = ("both", "video_only", "text_only", "text_shuffled", "noyear", "gray")
SHUFFLE_SEED = 0  # text_shuffled: the same swap of texts for every training seed


def available_conditions(fusion: str, text_variant: str, video_encoder: str) -> set[str]:
    """Conditions a model can be run under, from what it reads."""
    gray = {"gray"} if video_encoder.endswith("-gray") else set()
    noyear = {"noyear"} if text_variant == "noyear" else set()
    if fusion == "text_only":
        return {"text_only", "text_shuffled"} | noyear
    if fusion in MASK_TOKEN_FUSIONS:
        return {"both", "video_only", "text_shuffled"} | noyear | gray
    return {"video_only"} | gray


def conditions_of(cfg: DictConfig) -> list[str]:
    """Conditions to write, checked against the model; ``auto`` is the model's regular output."""
    regular = "text_only" if cfg.fusion == "text_only" else "video_only"
    if cfg.fusion in MASK_TOKEN_FUSIONS:
        regular = "both"
    first = regular if cfg.condition == "auto" else str(cfg.condition)
    conditions = list(dict.fromkeys([first, *cfg.get("extra_conditions", [])]))
    unknown = sorted(set(conditions) - set(CONDITIONS))
    if unknown:
        raise ValueError(f"unknown conditions {unknown}, expected some of {CONDITIONS}")
    allowed = available_conditions(cfg.fusion, cfg.text_variant, cfg.video_encoder)
    refused = sorted(set(conditions) - allowed)
    if refused:
        raise ValueError(
            f"conditions {refused} are not available for fusion {cfg.fusion!r} with "
            f"{cfg.video_encoder} and text {cfg.text_variant!r}, expected some of {sorted(allowed)}"
        )
    return conditions


def build_fusion(
    name: str, d_video: int, d_text: int | None, d_h: int, dropout: float = 0.0
) -> nn.Module:
    if name in FUSIONS:
        return FUSIONS[name](d_video, d_h)
    if name in TEXT_FUSIONS and d_text is None:
        raise ValueError(f"fusion {name!r} needs the text features")
    if name == "cross_attn":
        return fusion_lib.build_fusion(name, d_video, d_text or 0, d_model=d_h, dropout=dropout)
    return fusion_lib.build_fusion(name, d_video, d_text or 0, d_h=d_h, dropout=dropout)


class Predictor(nn.Module):
    def __init__(self, fusion: nn.Module, head: Head) -> None:
        super().__init__()
        self.fusion = fusion
        self.head = head

    def forward(
        self,
        v_tok: torch.Tensor,
        v_mask: torch.Tensor,
        t_tok: torch.Tensor | None = None,
        t_mask: torch.Tensor | None = None,
        *,
        text_missing: bool = False,
    ) -> torch.Tensor:
        extra = {"text_missing": True} if text_missing else {}
        return self.head(self.fusion(v_tok, v_mask, t_tok, t_mask, **extra))


@dataclass
class TextBank:
    """Film-level text states, one row per movie id (cache ``text/clap-<variant>/movies_*``)."""

    row: dict[str, int]
    tokens: torch.Tensor  # M x L x d, float16 (cast to float32 per batch)
    mask: torch.Tensor  # M x L, bool

    @property
    def d_text(self) -> int:
        return int(self.tokens.shape[-1])

    def batch(self, movies: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        missing = [movie for movie in movies if movie not in self.row]
        if missing:
            raise KeyError(f"no text for movies {sorted(set(missing))[:5]}")
        index = torch.tensor([self.row[movie] for movie in movies])
        return self.tokens[index].float(), self.mask[index]


def load_texts(text_dir: Path, text_input: str = "tokens") -> TextBank:
    """CLAP text states of the movies, or (``pooled``) their final CLAP vector as one token."""
    features = read_features(text_dir, "movies", mmap=False)
    if text_input == "pooled":
        tokens = features.pooled[:, None]
        mask = np.ones(tokens.shape[:2], dtype=bool)
    elif text_input != "tokens":
        raise ValueError(f"text_input must be 'tokens' or 'pooled', got {text_input!r}")
    elif features.tokens is None or features.mask is None:
        raise ValueError(
            f"{text_dir}: the text cache has no tokens; use text_input=pooled or add the variant "
            "to token_variants"
        )
    else:
        tokens, mask = features.tokens, features.mask
    return TextBank(
        row={movie: row for row, movie in enumerate(features.ids)},
        tokens=torch.from_numpy(np.asarray(tokens)),
        mask=torch.from_numpy(np.asarray(mask)),
    )


def shuffled_movies(movies: Sequence[str], seed: int) -> dict[str, str]:
    """``movie -> movie whose text it receives``, a derangement: no movie keeps its own text."""
    order = sorted(set(movies))
    if len(order) < 2:
        raise ValueError("shuffling the texts needs at least two movies")
    random.Random(seed).shuffle(order)
    return {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}


@dataclass
class Split:
    ids: list[str]
    v_tok: torch.Tensor  # N x L x d, float32
    v_mask: torch.Tensor  # N x L, bool
    z: torch.Tensor  # N x 512, unit norm
    groups: torch.Tensor  # N, one integer per clip
    texts: TextBank | None = None  # shared by all splits, indexed through the movie of a segment
    text_ids: list[str] | None = None  # optional per-segment keys for external scene captions

    def subset(self, rows: np.ndarray) -> "Split":
        index = torch.from_numpy(rows)
        return Split(
            [self.ids[i] for i in rows],
            self.v_tok[index],
            self.v_mask[index],
            self.z[index],
            self.groups[index],
            self.texts,
            None if self.text_ids is None else [self.text_ids[i] for i in rows],
        )

    def text_batch(
        self, rows: Sequence[int], source: dict[str, str] | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Text states of the movies of ``rows`` (or of the movies ``source`` maps them to)."""
        if self.texts is None:
            return None, None
        keys = (
            [self.text_ids[row] for row in rows]
            if self.text_ids is not None
            else [movie_of(self.ids[row]) for row in rows]
        )
        return self.texts.batch([source[m] for m in keys] if source else keys)


def load_split(
    video_dir: Path, target_dir: Path, split: str, texts: TextBank | None = None
) -> Split:
    """Video tokens and targets of one cache split, aligned on segment ids."""
    features = read_features(video_dir, split, mmap=False)
    target_ids, z = read_targets(target_dir, split)
    target_row = {segment_id: row for row, segment_id in enumerate(target_ids)}
    rows = [row for row, segment_id in enumerate(features.ids) if segment_id in target_row]
    missing = len(features.ids) - len(rows)
    if missing:
        log.warning("%s: %d segments have video but no target", split, missing)
    if not rows:
        raise ValueError(f"{split}: no segment has both video features and a target")
    ids = [features.ids[row] for row in rows]
    if features.tokens is None or features.mask is None:
        tokens, mask = features.pooled[rows][:, None], np.ones((len(rows), 1), dtype=bool)
    else:
        tokens, mask = features.tokens[rows], features.mask[rows]
    clips = {clip: i for i, clip in enumerate(dict.fromkeys(clip_of(s) for s in ids))}
    return Split(
        ids=ids,
        v_tok=torch.from_numpy(np.asarray(tokens, dtype=np.float32)),
        v_mask=torch.from_numpy(np.asarray(mask)),
        z=torch.from_numpy(z[[target_row[s] for s in ids]].astype(np.float32)),
        groups=torch.tensor([clips[clip_of(s)] for s in ids]),
        texts=texts,
    )


@torch.no_grad()
def predict(
    model: Predictor,
    split: Split,
    device: torch.device,
    batch_size: int,
    *,
    source: dict[str, str] | None = None,
    text_missing: bool = False,
) -> torch.Tensor:
    """Predictions of a split. ``source`` swaps the texts between movies, ``text_missing``
    replaces them by the mask token; both default to the real text."""
    model.eval()
    out = []
    for i in range(0, len(split.ids), batch_size):
        rows = range(i, min(i + batch_size, len(split.ids)))
        t_tok, t_mask = split.text_batch(rows, source)
        z_hat = model(
            split.v_tok[i : i + batch_size].to(device),
            split.v_mask[i : i + batch_size].to(device),
            None if t_tok is None else t_tok.to(device),
            None if t_mask is None else t_mask.to(device),
            text_missing=text_missing,
        )
        out.append(z_hat.float().cpu())
    return torch.cat(out)


def predict_condition(
    model: Predictor,
    split: Split,
    device: torch.device,
    batch_size: int,
    condition: str,
    fusion: str,
) -> torch.Tensor:
    """Predictions under a condition (see :func:`conditions_of`).

    A video-only fusion reads no text: only its own outputs (``video_only``, ``gray``) exist.
    ``text_only`` is the output of the TextOnly model itself: a fusion trained with both
    modalities has no null video, so it cannot be asked for it.
    """
    if split.texts is None:
        if condition not in ("video_only", "gray"):
            raise ValueError(f"condition {condition!r} needs the text: fusion {fusion!r} has none")
        return predict(model, split, device, batch_size)
    if condition in ("both", "noyear", "gray"):
        return predict(model, split, device, batch_size)
    if condition == "video_only":
        if fusion not in MASK_TOKEN_FUSIONS:
            raise ValueError(f"fusion {fusion!r} has no mask token for the video_only condition")
        return predict(model, split, device, batch_size, text_missing=True)
    if condition == "text_shuffled":
        source = shuffled_movies([movie_of(s) for s in split.ids], SHUFFLE_SEED)
        return predict(model, split, device, batch_size, source=source)
    if condition == "text_only" and fusion == "text_only":
        return predict(model, split, device, batch_size)
    raise ValueError(f"condition {condition!r} is not available for fusion {fusion!r}")


def recall_at_k(z_hat: torch.Tensor, z: torch.Tensor, k: int) -> float:
    """Cross-film R@k for early stopping; ties use average rank."""
    return _recall_at_k(z_hat, z, k)


def fit(
    model: Predictor,
    train: Split,
    val: Split,
    cfg: DictConfig,
    device: torch.device,
) -> tuple[Predictor, float]:
    """AdamW with early stopping on validation R@10; returns the best model and its R@10."""
    criterion = InfoNCE().to(device) if cfg.objective == "infonce" else None
    params = list(model.parameters()) + ([] if criterion is None else list(criterion.parameters()))
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    val_rows = evaluation_rows(val.ids)
    generator = torch.Generator().manual_seed(cfg.seed)
    best, best_state, stale = -1.0, copy.deepcopy(model.state_dict()), 0
    for epoch in range(cfg.max_epochs):
        model.train()
        order = torch.randperm(len(train.ids), generator=generator)
        losses = []
        for start in range(0, len(order), cfg.batch_size):
            rows = order[start : start + cfg.batch_size]
            if len(rows) < 2:
                continue
            t_tok, t_mask = train.text_batch(rows.tolist())
            z_hat = model(
                train.v_tok[rows].to(device),
                train.v_mask[rows].to(device),
                None if t_tok is None else t_tok.to(device),
                None if t_mask is None else t_mask.to(device),
            )
            z = train.z[rows].to(device)
            if criterion is None:
                loss = cosine_loss(z_hat, z)
            else:
                loss = criterion(z_hat, z, train.groups[rows].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        z_val = predict(model, val, device, cfg.batch_size)
        r10 = recall_at_k(z_val[val_rows], val.z[val_rows], 10)
        log.info("epoch %d: loss %.4f, val R@10 %.4f", epoch, float(np.mean(losses)), r10)
        if r10 > best:
            best, best_state, stale = r10, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, best


def build(cfg: DictConfig, d_video: int, d_text: int | None = None) -> Predictor:
    fusion = build_fusion(cfg.fusion, d_video, d_text, cfg.d_h, cfg.fusion_dropout)
    head = Head(cfg.d_h, hidden=cfg.hidden, n_hypotheses=cfg.n_hypotheses, dropout=cfg.dropout)
    return Predictor(fusion, head)


def run(cfg: DictConfig) -> dict[str, float]:
    conditions = conditions_of(cfg)
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    features_dir = Path(cfg.paths.features_dir)
    video_dir = features_dir / "video" / cfg.video_encoder
    target_dir = features_dir / "music" / "clap"
    texts = None
    if cfg.fusion in TEXT_FUSIONS:
        texts = load_texts(features_dir / "text" / f"clap-{cfg.text_variant}", cfg.text_input)
    full_train = load_split(video_dir, target_dir, "train", texts)
    movies = [movie_of(s) for s in full_train.ids]
    held_out = val_movies(Path(cfg.val_movies_file), movies)
    is_val = np.array([m in held_out for m in movies])
    # Optional third part: early stopping on other films than the evaluated ones (cross-validation)
    stop_file = cfg.get("stop_movies_file")
    stop_movies = set(Path(stop_file).read_text().split()) if stop_file else set()
    if stop_movies & held_out:
        raise ValueError("stop_movies_file and val_movies_file share films")
    is_stop = np.array([m in stop_movies for m in movies])
    train = full_train.subset(np.flatnonzero(~is_val & ~is_stop))
    val = full_train.subset(np.flatnonzero(is_val))
    stop = full_train.subset(np.flatnonzero(is_stop)) if stop_movies else val
    splits = [("val", val)]
    if cfg.get("write_test", True):
        splits.append(("test", load_split(video_dir, target_dir, "test", texts)))
    log.info(
        "segments: %d train, %d early stopping, %s",
        len(train.ids),
        len(stop.ids),
        ", ".join(f"{len(split.ids)} {name}" for name, split in splits),
    )

    model = build(cfg, train.v_tok.shape[-1], None if texts is None else texts.d_text).to(device)
    model, best = fit(model, train, stop, cfg, device)

    out = Path(cfg.outputs_dir)
    ckpt = out / "ckpt" / cfg.method / f"seed{cfg.seed}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "val_r10": best,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        ckpt,
    )
    for condition in conditions:
        for name, split in splits:
            z_hat = predict_condition(model, split, device, cfg.batch_size, condition, cfg.fusion)
            path = prediction_path(out / "preds", cfg.method, cfg.seed, name, condition)
            save_predictions(path, Predictions(split.ids, z_hat.numpy().astype(np.float32)))
    log.info("best val R@10 %.4f; predictions in %s", best, out / "preds" / cfg.method)
    return {"val_r10": best}


@hydra.main(version_base=None, config_path="../../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()

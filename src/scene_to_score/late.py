"""B2: late fusion of two sets of predictions. No module, no training.

``z_hat = normalise(alpha * z_hat_video + (1 - alpha) * z_hat_text)``, with ``alpha`` taken on a
grid from 0 to 1 in steps of 0.1 and chosen on the validation split (best R@10 of the combined
prediction against the real music vectors). One ``alpha`` per seed; the video-only and text-only
predictions of the same seed are combined, then written in format 1.5 under the method
``out_method`` for ``val`` and ``test``.

Predictions read: ``<preds_dir>/<video_method>/seed<k>/<split>_<condition>.npz`` and the same
for ``text_method``. Targets: ``<features_dir>/music/clap/val_{ids.txt,z.npy}`` (format 1.3).
"""

import json
import logging
from collections.abc import Sequence
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from scene_to_score.predictions import (
    Predictions,
    load_predictions,
    prediction_path,
    save_predictions,
)

log = logging.getLogger(__name__)

ALPHAS = tuple(round(0.1 * step, 1) for step in range(11))


def normalise(z: np.ndarray) -> np.ndarray:
    """L2-normalise the last axis (float32); a null vector stays null instead of becoming NaN."""
    z = z.astype(np.float32)
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    return z / np.maximum(norm, 1e-12)


def combine(z_video: np.ndarray, z_text: np.ndarray, alpha: float) -> np.ndarray:
    """``normalise(alpha * z_video + (1 - alpha) * z_text)``, both of shape (N, d)."""
    if z_video.shape != z_text.shape or z_video.ndim != 2:
        raise ValueError(f"need two (N, d) arrays, got {z_video.shape} and {z_text.shape}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return normalise(alpha * z_video + (1.0 - alpha) * z_text)


def recall_at_k(z_hat: np.ndarray, targets: np.ndarray, k: int = 10, chunk: int = 1024) -> float:
    """Share of rows whose own target is among the ``k`` most similar of all ``targets``.

    Row ``i`` of ``z_hat`` is matched with row ``i`` of ``targets``. This is only used to pick
    alpha; the reported metrics come from the common evaluation script (C3).
    """
    n = z_hat.shape[0]
    if targets.shape[0] != n:
        raise ValueError(f"{n} predictions but {targets.shape[0]} targets")
    hits = 0
    for start in range(0, n, chunk):
        sims = z_hat[start : start + chunk] @ targets.T
        own = sims[np.arange(sims.shape[0]), np.arange(start, start + sims.shape[0])]
        ranks = 1 + (sims > own[:, None]).sum(axis=1)
        hits += int((ranks <= k).sum())
    return hits / n


def select_alpha(
    z_video: np.ndarray,
    z_text: np.ndarray,
    targets: np.ndarray,
    alphas: Sequence[float] = ALPHAS,
    k: int = 10,
) -> tuple[float, dict[float, float]]:
    """The alpha with the best validation R@k (the first one on a tie) and every score."""
    scores = {a: recall_at_k(combine(z_video, z_text, a), targets, k) for a in alphas}
    best = max(scores, key=lambda a: scores[a])
    return best, scores


def _single(pred: Predictions, path: Path) -> np.ndarray:
    if pred.z_hat.ndim != 2:
        raise ValueError(f"{path}: late fusion needs one vector per segment, not (N, K, d)")
    return pred.z_hat


def _aligned(
    first: Predictions, second: Predictions, first_path: Path, second_path: Path
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Both predictions in the order of the first one; the two files must cover the same ids."""
    if set(first.segment_ids) != set(second.segment_ids):
        raise ValueError(f"{first_path} and {second_path} do not hold the same segment ids")
    row = {segment_id: i for i, segment_id in enumerate(second.segment_ids)}
    order = [row[segment_id] for segment_id in first.segment_ids]
    return (
        first.segment_ids,
        _single(first, first_path),
        _single(second, second_path)[order],
    )


def load_targets(features_dir: Path, split: str, ids: Sequence[str]) -> np.ndarray:
    """Real CLAP music vectors (float32, N x 512) of ``ids``, from ``music/clap/``."""
    folder = features_dir / "music" / "clap"
    stored = (folder / f"{split}_ids.txt").read_text().split()
    z = np.load(folder / f"{split}_z.npy", mmap_mode="r")
    row = {segment_id: i for i, segment_id in enumerate(stored)}
    missing = [segment_id for segment_id in ids if segment_id not in row]
    if missing:
        raise KeyError(f"{len(missing)} segment ids have no target in {folder}: {missing[:3]}")
    return np.asarray(z[[row[segment_id] for segment_id in ids]], dtype=np.float32)


def run_seed(
    preds_dir: Path,
    features_dir: Path,
    *,
    video_method: str,
    text_method: str,
    out_method: str,
    seed: int,
    condition: str = "both",
    video_condition: str | None = None,
    text_condition: str | None = None,
    reuse_alpha: bool = False,
    splits: Sequence[str] = ("val", "test"),
    alphas: Sequence[float] = ALPHAS,
) -> float:
    """Choose alpha on val, write the combined predictions of every split, return alpha.

    The predictions of the two models are read under ``video_condition`` and ``text_condition``
    (both default to ``condition``) and written under ``condition``. With ``reuse_alpha`` the
    alpha already chosen for this method and seed (``alpha.json``) is used instead of a new
    selection: this is how the ``text_shuffled`` ablation keeps the alpha of the real texts.
    """
    video_condition = video_condition or condition
    text_condition = text_condition or condition
    out_val = prediction_path(preds_dir, out_method, seed, "val", condition)
    alpha_file = out_val.with_name("alpha.json")
    v_path = prediction_path(preds_dir, video_method, seed, "val", video_condition)
    t_path = prediction_path(preds_dir, text_method, seed, "val", text_condition)
    pair = (load_predictions(v_path), load_predictions(t_path))
    ids, z_v, z_t = _aligned(*pair, v_path, t_path)
    if reuse_alpha:
        alpha, scores = float(json.loads(alpha_file.read_text())["alpha"]), {}
    else:
        alpha, scores = select_alpha(z_v, z_t, load_targets(features_dir, "val", ids), alphas)
    log.info("seed %d: alpha=%.1f, val R@10 by alpha: %s", seed, alpha, scores)

    for split in splits:
        v_path = prediction_path(preds_dir, video_method, seed, split, video_condition)
        t_path = prediction_path(preds_dir, text_method, seed, split, text_condition)
        if not (v_path.exists() and t_path.exists()):
            log.warning("seed %d: no %s predictions to combine, skipped", seed, split)
            continue
        pair = (load_predictions(v_path), load_predictions(t_path))
        ids, z_v, z_t = _aligned(*pair, v_path, t_path)
        out = prediction_path(preds_dir, out_method, seed, split, condition)
        save_predictions(out, Predictions(segment_ids=ids, z_hat=combine(z_v, z_t, alpha)))
    if not reuse_alpha:
        info = {"alpha": alpha, "val_r10_by_alpha": {str(a): s for a, s in scores.items()}}
        alpha_file.parent.mkdir(parents=True, exist_ok=True)
        alpha_file.write_text(json.dumps(info, indent=2) + "\n")
    return alpha


@hydra.main(version_base=None, config_path="../../configs", config_name="late")
def main(cfg: DictConfig) -> None:
    for seed in cfg.seeds:
        run_seed(
            Path(cfg.preds_dir),
            Path(cfg.paths.features_dir),
            video_method=cfg.video_method,
            text_method=cfg.text_method,
            out_method=cfg.out_method,
            seed=int(seed),
            condition=cfg.condition,
            video_condition=cfg.video_condition,
            text_condition=cfg.text_condition,
            reuse_alpha=cfg.reuse_alpha,
            splits=list(cfg.splits),
        )


if __name__ == "__main__":
    main()

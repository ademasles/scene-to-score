"""Cross-validation by film on the training films, for experiments that must not touch the test set.

Run with ``just cv``. Two steps:

- ``action=folds`` splits the films of the training cache into ``n_folds`` folds (seed 0) and
  writes ``splits/cv/fold<k>.txt``. Run ``k`` evaluates fold ``k``, stops early on fold ``k + 1``
  and trains on the others: ``val_movies_file=splits/cv/fold<k>.txt
  stop_movies_file=splits/cv/fold<k+1>.txt write_test=false method=<name>-fold<k>``.
- ``action=merge`` gathers the validation predictions of ``<name>-fold0`` ... into ``<name>-cv``,
  one file per seed, so that ``just compare`` scores every film once with the clips of all the
  other films as candidates.
"""

import logging
import random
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
from scene_to_score.train import movie_of

log = logging.getLogger(__name__)


def make_folds(movies: Sequence[str], n_folds: int = 5, seed: int = 0) -> list[list[str]]:
    """Distinct films shuffled with ``seed`` and dealt into ``n_folds`` folds of near-equal size."""
    films = sorted(set(movies), key=int)
    if n_folds < 3:
        raise ValueError("n_folds must be at least 3: one evaluated, one for early stopping, rest")
    if len(films) < n_folds:
        raise ValueError(f"{len(films)} films cannot fill {n_folds} folds")
    random.Random(seed).shuffle(films)
    return [sorted(films[k::n_folds], key=int) for k in range(n_folds)]


def write_folds(folds: Sequence[Sequence[str]], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, fold in enumerate(folds):
        path = directory / f"fold{k}.txt"
        path.write_text("".join(f"{m}\n" for m in fold))
        paths.append(path)
    return paths


def merge_folds(
    preds_dir: Path, method: str, n_folds: int, seed: int, condition: str
) -> Predictions:
    """The validation predictions of every fold of ``method`` for one seed, in fold order."""
    ids: list[str] = []
    z: list[np.ndarray] = []
    films: set[str] = set()
    for k in range(n_folds):
        path = prediction_path(preds_dir, f"{method}-fold{k}", seed, "val", condition)
        pred = load_predictions(path)
        fold_films = {movie_of(s) for s in pred.segment_ids}
        if fold_films & films:
            raise ValueError(f"{path}: films already evaluated by an earlier fold")
        films |= fold_films
        ids.extend(pred.segment_ids)
        z.append(pred.z_hat)
    return Predictions(ids, np.concatenate(z))


def _seeds(preds_dir: Path, method: str, n_folds: int, condition: str) -> list[int]:
    """Seeds present for every fold of ``method``."""
    found = []
    for k in range(n_folds):
        name = prediction_path(preds_dir, f"{method}-fold{k}", 0, "val", condition).name
        found.append(
            {
                int(p.parent.name.removeprefix("seed"))
                for p in (preds_dir / f"{method}-fold{k}").glob(f"seed*/{name}")
            }
        )
    seeds = sorted(set.intersection(*found))
    if not seeds:
        raise FileNotFoundError(f"no seed has val_{condition}.npz for all folds of {method}")
    if any(s != set(seeds) for s in found):
        log.warning("%s: keeping the seeds every fold has, %s", method, seeds)
    return seeds


@hydra.main(version_base=None, config_path="../../configs", config_name="cv")
def main(cfg: DictConfig) -> None:
    if cfg.action == "folds":
        ids = (Path(cfg.paths.features_dir) / "music" / "clap" / "train_ids.txt").read_text()
        folds = make_folds([movie_of(s) for s in ids.split()], cfg.n_folds, cfg.seed)
        for path, fold in zip(write_folds(folds, Path(cfg.folds_dir)), folds, strict=True):
            log.info("%s: %d films", path, len(fold))
    elif cfg.action == "merge":
        preds_dir = Path(cfg.preds_dir)
        for method in cfg.methods:
            for seed in _seeds(preds_dir, method, cfg.n_folds, cfg.condition):
                merged = merge_folds(preds_dir, method, cfg.n_folds, seed, cfg.condition)
                path = prediction_path(preds_dir, f"{method}-cv", seed, "val", cfg.condition)
                save_predictions(path, merged)
                log.info("%s: %d segments", path, len(merged.segment_ids))
    else:
        raise ValueError(f"action must be folds or merge, got {cfg.action!r}")


if __name__ == "__main__":
    main()

"""Common evaluation of every prediction file (``predictions.py``), and reference predictions.

Run with ``just evaluate`` (validation) or ``just evaluate split=test confirm_test=true`` once,
at the end. Every ``<preds_dir>/<method>/seed<k>/<split>_<condition>.npz`` is scored against the
real CLAP music vectors, on the middle segment of each clip:

- between-film candidates are the true clip and all clips from other films;
- intra-film candidates are all clips from the query's film;
- tied candidates receive their average rank;
- ``r@1``, ``r@5``, ``r@10``, chance, median rank and MRR are reported for both protocols;
- multi-hypothesis predictions use the maximum similarity per candidate (no oracle), and also
  report the best rank from any one head (oracle);
- ``r@10_film``: R@10 averaged per film first, so a film with many clips does not dominate;
- ``r@10_lo`` and ``r@10_hi``: a 95 % bootstrap interval of R@10 that resamples films (the
  clips of a film are not independent), so it shows what another set of films could give;
- collapse: ``pred_pairwise_cos`` against ``target_pairwise_cos`` (mean cosine between two
  different clips). A prediction that collapses to the mean music has a pairwise cosine near 1;
  ``cos_to_target`` is the mean cosine between a prediction and its own music.

Seeds are averaged (mean ± sample standard deviation) per method and condition, and the table
is written to ``<out_dir>/<split>.md`` with every file's scores in ``<split>.json``.

``just baselines`` writes random, mean-music, and untrained CLAP-text references as prediction
``.npz`` files. It also writes the nearest-video reference used by the existing workflow.
"""

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from scene_to_score.features.cache import read_features, read_targets
from scene_to_score.late import load_targets, normalise
from scene_to_score.metrics import retrieval_ranks
from scene_to_score.predictions import (
    SPLITS,
    Predictions,
    load_predictions,
    prediction_path,
    save_predictions,
)
from scene_to_score.train import evaluation_rows, movie_of, val_movies

log = logging.getLogger(__name__)

KS = (1, 5, 10)
_FILE = re.compile(r"(?P<split>val|test)_(?P<condition>[a-z0-9][a-z0-9_-]*)\.npz")


def ranks(
    z_hat: np.ndarray,
    z: np.ndarray,
    chunk: int = 1024,
    candidate_mask: np.ndarray | None = None,
    *,
    oracle: bool = False,
) -> np.ndarray:
    """1-based average-tie ranks; K heads use their maximum per candidate unless oracle."""
    n = z.shape[0]
    if z_hat.shape[0] != n:
        raise ValueError(f"{z_hat.shape[0]} predictions but {n} targets")
    pred = torch.from_numpy(np.ascontiguousarray(z_hat, dtype=np.float32))
    targets = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32))
    mask = (
        None
        if candidate_mask is None
        else torch.from_numpy(np.ascontiguousarray(candidate_mask, dtype=bool))
    )
    return retrieval_ranks(
        pred, targets, candidate_mask=mask, oracle=oracle, chunk_size=chunk
    ).numpy()


def _masked_ranks(
    z_hat: np.ndarray, z: np.ndarray, candidate_mask: np.ndarray, *, oracle: bool = False
) -> np.ndarray:
    return ranks(z_hat, z, candidate_mask=candidate_mask, oracle=oracle)


def pairwise_cos(z: np.ndarray) -> float:
    """Mean cosine between two different rows of unit vectors: (|sum|^2 - n) / (n (n - 1))."""
    n = z.shape[0]
    if n < 2:
        return float("nan")
    total = z.astype(np.float64).sum(axis=0)
    return float((total @ total - n) / (n * (n - 1)))


def film_bootstrap(
    films: Sequence[str], hits: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95 % interval of the hit rate when the films (with all their clips) are resampled."""
    names = sorted(set(films))
    index = {name: i for i, name in enumerate(names)}
    film_of = np.array([index[f] for f in films])
    total = np.bincount(film_of, weights=hits.astype(np.float64), minlength=len(names))
    count = np.bincount(film_of, minlength=len(names)).astype(np.float64)
    draws = np.random.default_rng(seed).integers(0, len(names), size=(n_boot, len(names)))
    rates = total[draws].sum(axis=1) / count[draws].sum(axis=1)
    low, high = np.quantile(rates, [0.025, 0.975])
    return float(low), float(high)


def scores(ids: Sequence[str], z_hat: np.ndarray, z: np.ndarray) -> dict[str, float]:
    """Every metric of one prediction file, on the middle segment of each clip."""
    rows = evaluation_rows(ids)
    predictions, targets = z_hat[rows], z[rows]
    films = np.array([movie_of(ids[int(row)]) for row in rows])
    n = len(rows)
    same_film = films[:, None] == films[None, :]
    between_film = ~same_film
    np.fill_diagonal(between_film, True)
    between_rank = _masked_ranks(predictions, targets, between_film)
    intra_rank = _masked_ranks(predictions, targets, same_film)

    def add_rank_metrics(prefix: str, rank: np.ndarray, candidate_counts: np.ndarray) -> None:
        for k in KS:
            out[f"{prefix}r@{k}"] = float((rank <= k).mean())
        out[f"{prefix}chance@10"] = float(np.minimum(1.0, 10.0 / candidate_counts).mean())
        out[f"{prefix}median_rank"] = float(np.median(rank))
        out[f"{prefix}mrr"] = float((1.0 / rank).mean())

    out: dict[str, float] = {}
    add_rank_metrics("", between_rank, between_film.sum(axis=1))
    add_rank_metrics("intra_", intra_rank, same_film.sum(axis=1))
    if z_hat.ndim == 3 and z_hat.shape[1] > 1:
        oracle_rank = _masked_ranks(predictions, targets, between_film, oracle=True)
        intra_oracle_rank = _masked_ranks(predictions, targets, same_film, oracle=True)
        add_rank_metrics("oracle_", oracle_rank, between_film.sum(axis=1))
        add_rank_metrics("intra_oracle_", intra_oracle_rank, same_film.sum(axis=1))

    by_film: dict[str, list[bool]] = {}
    for film, rank in zip(films, between_rank, strict=True):
        by_film.setdefault(film, []).append(bool(rank <= 10))
    out["r@10_film"] = float(np.mean([np.mean(hits) for hits in by_film.values()]))
    out["r@10_lo"], out["r@10_hi"] = film_bootstrap(films.tolist(), between_rank <= 10)
    first = predictions if z_hat.ndim == 2 else predictions[:, 0]
    out["pred_pairwise_cos"] = pairwise_cos(first)
    out["target_pairwise_cos"] = pairwise_cos(targets)
    out["cos_to_target"] = float((first * targets).sum(axis=1).mean())
    out["n_clips"] = float(n)
    out["n_films"] = float(len(by_film))
    return out


def prediction_files(preds_dir: Path, split: str, methods: Sequence[str] | None) -> list[Path]:
    """``<method>/seed<k>/<split>_<condition>.npz`` files, sorted, for the methods asked."""
    files = []
    for path in sorted(preds_dir.glob(f"*/seed*/{split}_*.npz")):
        match = _FILE.fullmatch(path.name)
        if match and (methods is None or path.parent.parent.name in methods):
            files.append(path)
    return files


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean and sample standard deviation over seeds, per method and condition."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["method"], row["condition"]), []).append(row)
    table = []
    for (method, condition), members in groups.items():
        entry: dict[str, Any] = {"method": method, "condition": condition, "seeds": len(members)}
        for key, value in members[0].items():
            if isinstance(value, float):
                values = np.array([m[key] for m in members], dtype=np.float64)
                entry[key] = float(values.mean())
                entry[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        table.append(entry)
    return sorted(table, key=lambda e: -e["r@10"])


def markdown(table: list[dict[str, Any]], split: str) -> str:
    def pm(entry: dict[str, Any], key: str, digits: int = 4) -> str:
        if key not in entry:
            return "—"
        if entry["seeds"] == 1:
            return f"{entry[key]:.{digits}f}"
        return f"{entry[key]:.{digits}f} ± {entry[f'{key}_std']:.{digits}f}"

    lines = [
        f"# Evaluation on {split}",
        "",
        "Middle segment of each clip; between-film candidates are the true clip plus clips from "
        "other films, while intra-film candidates are clips from the same film. Ties use average "
        "rank. Mean ± standard deviation over seeds; in brackets, the 95 % interval of "
        "between-film R@10 when films are resampled.",
        "",
        "| Method | Condition | Seeds | Between R@1 | Between R@10 [95% CI] | Between median "
        "| Between MRR | Intra R@1 | Intra R@10 | Intra median | Intra MRR | Oracle R@1 "
        "| Oracle R@10 | Oracle median | Oracle MRR | R@10 per film |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for e in table:
        interval = (
            f" [{e['r@10_lo']:.3f}, {e['r@10_hi']:.3f}]"
            if "r@10_lo" in e and "r@10_hi" in e
            else ""
        )
        lines.append(
            f"| {e['method']} | {e['condition']} | {e['seeds']} | {pm(e, 'r@1')} "
            f"| {pm(e, 'r@10')}{interval} "
            f"| {pm(e, 'median_rank', 1)} | {pm(e, 'mrr')} | {pm(e, 'intra_r@1')} "
            f"| {pm(e, 'intra_r@10')} | {pm(e, 'intra_median_rank', 1)} | {pm(e, 'intra_mrr')} "
            f"| {pm(e, 'oracle_r@1')} | {pm(e, 'oracle_r@10')} "
            f"| {pm(e, 'oracle_median_rank', 1)} | {pm(e, 'oracle_mrr')} "
            f"| {pm(e, 'r@10_film')} |"
        )
    return "\n".join(lines) + "\n"


def evaluate(
    preds_dir: Path,
    features_dir: Path,
    split: str,
    methods: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scores of every file, then the table over seeds."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    rows = []
    for path in prediction_files(preds_dir, split, methods):
        pred = load_predictions(path)
        z = load_targets(features_dir, split, pred.segment_ids)
        match = _FILE.fullmatch(path.name)
        assert match is not None
        row: dict[str, Any] = {
            "method": path.parent.parent.name,
            "seed": int(path.parent.name.removeprefix("seed")),
            "condition": match["condition"],
        }
        row |= scores(pred.segment_ids, pred.z_hat, z)
        rows.append(row)
        log.info("%s: R@10 %.4f", path, row["r@10"])
    if not rows:
        raise FileNotFoundError(f"no {split} predictions under {preds_dir}")
    return rows, aggregate(rows)


def split_ids(
    features_dir: Path, video_encoder: str, split: str, held_out: set[str]
) -> tuple[list[str], np.ndarray]:
    """Segment ids and pooled video features of a split (val = held-out films of train)."""
    cached = "train" if split in ("val", "fit") else split
    features = read_features(features_dir / "video" / video_encoder, cached, mmap=False)
    target_ids = set(read_targets(features_dir / "music" / "clap", cached)[0])
    keep = [
        i
        for i, s in enumerate(features.ids)
        if s in target_ids and (split == "test" or (movie_of(s) in held_out) == (split == "val"))
    ]
    pooled = normalise(np.asarray(features.pooled, dtype=np.float32)[keep])
    return [features.ids[i] for i in keep], pooled


def write_baselines(
    preds_dir: Path,
    features_dir: Path,
    video_encoder: str,
    val_movies_file: Path,
    text_variant: str = "full",
    splits: Sequence[str] = SPLITS,
) -> None:
    """Write all reference predictions using fit data that excludes validation films."""
    train_ids = read_targets(features_dir / "music" / "clap", "train")[0]
    held_out = val_movies(val_movies_file, [movie_of(s) for s in train_ids])
    fit_ids, fit_video = split_ids(features_dir, video_encoder, "fit", held_out)
    fit_z = load_targets(features_dir, "train", fit_ids)
    mean = normalise(fit_z.mean(axis=0, keepdims=True))
    text_features = read_features(
        features_dir / "text" / f"clap-{text_variant}", "movies", mmap=False
    )
    text_rows = {movie: row for row, movie in enumerate(text_features.ids)}
    text_z = normalise(np.asarray(text_features.pooled, dtype=np.float32))
    if text_z.shape[1] != fit_z.shape[1]:
        raise ValueError(
            f"text vectors have dimension {text_z.shape[1]}, music targets have {fit_z.shape[1]}"
        )
    rng = np.random.default_rng(0)
    for split in splits:
        ids, video = split_ids(features_dir, video_encoder, split, held_out)
        movie_ids = [movie_of(segment_id) for segment_id in ids]
        missing = sorted(set(movie_ids) - set(text_rows))
        if missing:
            raise KeyError(f"text cache {text_variant!r} is missing films: {missing[:3]}")

        random_z = normalise(rng.standard_normal((len(ids), fit_z.shape[1])).astype(np.float32))
        path = prediction_path(preds_dir, "baseline-random", 0, split, "none")
        save_predictions(path, Predictions(ids, random_z))

        constant = np.repeat(mean, len(ids), axis=0)
        path = prediction_path(preds_dir, "baseline-mean", 0, split, "none")
        save_predictions(path, Predictions(ids, constant))

        text_prediction = text_z[[text_rows[movie] for movie in movie_ids]]
        path = prediction_path(preds_dir, "baseline-text", 0, split, "text_only")
        save_predictions(path, Predictions(ids, text_prediction))

        nearest = np.concatenate(
            [(video[i : i + 1024] @ fit_video.T).argmax(1) for i in range(0, len(ids), 1024)]
        )
        method = f"baseline-nn-{video_encoder}"
        path = prediction_path(preds_dir, method, 0, split, "video_only")
        save_predictions(path, Predictions(ids, fit_z[nearest]))
        log.info("%s: %d segments, reference predictions written", split, len(ids))


@hydra.main(version_base=None, config_path="../../configs", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    preds_dir, features_dir = Path(cfg.preds_dir), Path(cfg.paths.features_dir)
    if cfg.mode == "baselines":
        write_baselines(
            preds_dir,
            features_dir,
            cfg.video_encoder,
            Path(cfg.val_movies_file),
            cfg.text_variant,
        )
        return
    if cfg.split == "test" and not cfg.confirm_test:
        raise ValueError("the test set is scored once, at the end: add confirm_test=true")
    methods = None if cfg.methods is None else list(cfg.methods)
    rows, table = evaluate(preds_dir, features_dir, cfg.split, methods)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cfg.split}.md").write_text(markdown(table, cfg.split))
    report = {"files": rows, "table": table}
    (out / f"{cfg.split}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(markdown(table, cfg.split))


if __name__ == "__main__":
    main()

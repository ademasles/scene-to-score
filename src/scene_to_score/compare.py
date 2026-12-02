"""Paired comparisons of methods, and R@10 with some films left out.

Run with ``just compare``. A method is named ``<method>:<condition>``, as in the prediction
folders. For each one, the between-film R@10 hit of every evaluated clip (middle segment, same
protocol as ``evaluate.py``) is averaged over the seeds. Two methods are then compared on the
same clips, and the difference is resampled by film: the same films are drawn for both methods,
so the interval says what another set of films could give, not another seed.

``exclude_movies`` drops films from the queries and from the candidates alike, for example a
test film that duplicates a training film. The chance level is recomputed on what remains.
"""

import json
import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from omegaconf import DictConfig

from scene_to_score.evaluate import ranks
from scene_to_score.late import load_targets
from scene_to_score.predictions import SPLITS, load_predictions, prediction_path
from scene_to_score.train import evaluation_rows, movie_of

log = logging.getLogger(__name__)

K = 10


@dataclass(frozen=True)
class Hits:
    """Between-film R@10 of one method: per clip (mean over seeds) and per seed."""

    clips: list[str]
    films: np.ndarray
    hits: np.ndarray
    per_seed: np.ndarray
    chance: float


def between_film_hits(
    ids: Sequence[str], z_hat: np.ndarray, z: np.ndarray, exclude: Collection[str] = ()
) -> tuple[list[str], np.ndarray, np.ndarray, float]:
    """Evaluated segment ids, their films, R@10 hits and the chance level, without ``exclude``."""
    rows = [int(r) for r in evaluation_rows(ids) if movie_of(ids[int(r)]) not in exclude]
    films = np.array([movie_of(ids[r]) for r in rows])
    candidates = films[:, None] != films[None, :]
    np.fill_diagonal(candidates, True)
    rank = ranks(z_hat[rows], z[rows], candidate_mask=candidates)
    chance = float(np.minimum(1.0, K / candidates.sum(axis=1)).mean())
    return [ids[r] for r in rows], films, rank <= K, chance


def parse_name(name: str) -> tuple[str, str]:
    method, sep, condition = name.partition(":")
    if not sep or not method or not condition:
        raise ValueError(f"name methods as <method>:<condition>, got {name!r}")
    return method, condition


def method_hits(
    preds_dir: Path, features_dir: Path, split: str, name: str, exclude: Collection[str] = ()
) -> Hits:
    """Hits of every seed of ``name`` on the same clips, averaged over the seeds."""
    method, condition = parse_name(name)
    pattern = prediction_path(preds_dir, method, 0, split, condition).name
    seeds = sorted(
        int(path.parent.name.removeprefix("seed"))
        for path in (preds_dir / method).glob(f"seed*/{pattern}")
    )
    if not seeds:
        raise FileNotFoundError(f"no {split}_{condition}.npz under {preds_dir / method}")
    clips: list[str] | None = None
    films = np.empty(0)
    chance = 0.0
    per_seed, stacked = [], []
    for seed in seeds:
        pred = load_predictions(prediction_path(preds_dir, method, seed, split, condition))
        z = load_targets(features_dir, split, pred.segment_ids)
        seed_clips, films, hits, chance = between_film_hits(
            pred.segment_ids, pred.z_hat, z, exclude
        )
        if clips is not None and seed_clips != clips:
            raise ValueError(f"{name}: seed {seed} is not evaluated on the same clips")
        clips = seed_clips
        stacked.append(hits.astype(np.float64))
        per_seed.append(float(hits.mean()))
    assert clips is not None
    return Hits(clips, films, np.mean(stacked, axis=0), np.array(per_seed), chance)


def paired_bootstrap(
    films: np.ndarray, diff: np.ndarray, n_boot: int = 5000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of ``diff`` over clips and its 95 % interval when films are resampled."""
    names, film_of = np.unique(films, return_inverse=True)
    total = np.bincount(film_of, weights=diff, minlength=len(names))
    count = np.bincount(film_of, minlength=len(names)).astype(np.float64)
    draws = np.random.default_rng(seed).integers(0, len(names), size=(n_boot, len(names)))
    means = total[draws].sum(axis=1) / count[draws].sum(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(diff.mean()), float(low), float(high)


def compare(a: Hits, b: Hits, n_boot: int = 5000, seed: int = 0) -> dict[str, float]:
    """R@10 of ``a`` minus ``b`` on the same clips, with its film-bootstrap interval."""
    if a.clips != b.clips:
        raise ValueError("the two methods are not evaluated on the same clips")
    mean, low, high = paired_bootstrap(a.films, a.hits - b.hits, n_boot, seed)
    return {"diff": mean, "lo": low, "hi": high}


def _pct(x: float) -> str:
    return f"{100 * x:+.1f}"


def markdown(
    split: str,
    exclude: Sequence[str],
    scores: dict[str, Hits],
    diffs: list[tuple[str, str, dict[str, float]]],
) -> str:
    any_hits = next(iter(scores.values()))
    title = f"# Between-film R@10, {split}"
    if exclude:
        title += f", without film{'s' if len(exclude) > 1 else ''} {', '.join(exclude)}"
    lines = [
        title,
        "",
        f"{len(any_hits.clips)} clips, {len(set(any_hits.films))} films, "
        f"chance {100 * any_hits.chance:.2f} %. Mean ± std over seeds, in %.",
        "",
        "| Method | Seeds | R@10 |",
        "|---|---|---|",
    ]
    for name, h in scores.items():
        std = h.per_seed.std(ddof=1) if len(h.per_seed) > 1 else 0.0
        lines.append(
            f"| {name} | {len(h.per_seed)} | {100 * h.hits.mean():.1f} ± {100 * std:.1f} |"
        )
    if diffs:
        lines += [
            "",
            "Paired differences (hits averaged over seeds, films resampled), in points.",
            "",
            "| Difference | R@10 | 95 % interval |",
            "|---|---|---|",
        ]
        for a, b, d in diffs:
            lines.append(f"| {a} - {b} | {_pct(d['diff'])} | [{_pct(d['lo'])} ; {_pct(d['hi'])}] |")
    return "\n".join(lines) + "\n"


@hydra.main(version_base=None, config_path="../../configs", config_name="compare")
def main(cfg: DictConfig) -> None:
    if cfg.split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {cfg.split!r}")
    if cfg.split == "test" and not cfg.confirm_test:
        raise ValueError("comparisons on the test set read its scores: add confirm_test=true")
    preds_dir, features_dir = Path(cfg.preds_dir), Path(cfg.paths.features_dir)
    exclude = [str(m) for m in cfg.exclude_movies]
    pairs = [(str(a), str(b)) for a, b in cfg.pairs]
    names = list(dict.fromkeys([*map(str, cfg.methods), *(n for pair in pairs for n in pair)]))
    scores = {
        name: method_hits(preds_dir, features_dir, cfg.split, name, set(exclude)) for name in names
    }
    diffs = [(a, b, compare(scores[a], scores[b], cfg.n_boot, cfg.seed)) for a, b in pairs]
    text = markdown(cfg.split, exclude, scores, diffs)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"compare_{cfg.split}" + "".join(f"_without_{m}" for m in exclude)
    (out / f"{stem}.md").write_text(text)
    report: dict[str, Any] = {
        "split": cfg.split,
        "exclude_movies": exclude,
        "methods": {
            n: {"r@10": float(h.hits.mean()), "per_seed": h.per_seed.tolist(), "chance": h.chance}
            for n, h in scores.items()
        },
        "differences": [{"a": a, "b": b, **d} for a, b, d in diffs],
    }
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    main()

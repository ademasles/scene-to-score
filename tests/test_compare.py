"""Paired comparisons and film exclusion, on small constructed caches (CPU, tmp_path)."""

from pathlib import Path

import numpy as np
import pytest

from scene_to_score.compare import (
    between_film_hits,
    compare,
    markdown,
    method_hits,
    paired_bootstrap,
    parse_name,
)
from scene_to_score.features.cache import write_targets
from scene_to_score.late import normalise
from scene_to_score.predictions import Predictions, prediction_path, save_predictions


def _targets(root: Path, movies: range, rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
    ids = [f"{m}_{c}_0_3000@{s}" for m in movies for c in range(3) for s in (0, 1000, 2000)]
    z = normalise(rng.normal(size=(len(ids), 64)))
    write_targets(root / "music" / "clap", "test", ids, z, {"encoder": "clap"})
    return ids, z


def _save(preds: Path, method: str, condition: str, ids: list[str], z: np.ndarray) -> None:
    for seed in range(3):
        path = prediction_path(preds, method, seed, "test", condition)
        save_predictions(path, Predictions(ids, normalise(z.astype(np.float32))))


def test_hits_use_one_clip_per_middle_segment_and_drop_excluded_films() -> None:
    rng = np.random.default_rng(0)
    ids = [f"{m}_{c}_0_3000@{s}" for m in range(4) for c in range(2) for s in (0, 1000, 2000)]
    z = normalise(rng.normal(size=(len(ids), 32)))
    clips, films, hits, chance = between_film_hits(ids, z, z)
    assert len(clips) == 8 and all(c.endswith("@1000") for c in clips)
    assert hits.all() and chance == 1.0  # 7 candidates at most, so the top 10 holds them all
    clips, films, _, _ = between_film_hits(ids, z, z, exclude={"2"})
    assert "2" not in set(films) and len(clips) == 6


def test_paired_bootstrap_is_centred_and_film_level() -> None:
    films = np.repeat(np.arange(20).astype(str), 5)
    mean, low, high = paired_bootstrap(films, np.zeros(100))
    assert (mean, low, high) == (0.0, 0.0, 0.0)
    diff = np.where(np.arange(100) < 50, 1.0, 0.0)  # films 0-9 gain, films 10-19 do not
    mean, low, high = paired_bootstrap(films, diff, n_boot=2000)
    assert mean == pytest.approx(0.5) and 0.0 < low < 0.5 < high < 1.0


def test_compare_finds_a_better_method_and_leaves_out_a_film(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    features, preds = tmp_path / "features", tmp_path / "preds"
    ids, z = _targets(features, range(30), rng)
    _save(preds, "good", "both", ids, z + 0.05 * rng.normal(size=z.shape))
    _save(preds, "bad", "both", ids, rng.normal(size=z.shape))

    good = method_hits(preds, features, "test", "good:both")
    bad = method_hits(preds, features, "test", "bad:both")
    assert len(good.per_seed) == 3 and good.hits.mean() > bad.hits.mean()
    d = compare(good, bad, n_boot=500)
    assert d["lo"] > 0 and d["lo"] <= d["diff"] <= d["hi"]

    without = method_hits(preds, features, "test", "good:both", exclude={"0"})
    assert len(without.clips) == len(good.clips) - 3 and without.chance > good.chance
    with pytest.raises(ValueError, match="same clips"):
        compare(without, bad)

    text = markdown("test", ["0"], {"good:both": without}, [("good:both", "bad:both", d)])
    assert "without film 0" in text and "good:both - bad:both" in text


def test_names_and_missing_predictions(tmp_path: Path) -> None:
    assert parse_name("early-vjepa2:both") == ("early-vjepa2", "both")
    with pytest.raises(ValueError):
        parse_name("early-vjepa2")
    with pytest.raises(FileNotFoundError):
        method_hits(tmp_path, tmp_path, "test", "missing:both")

"""Cross-validation folds by film and merging their validation predictions (CPU, tmp_path)."""

from pathlib import Path

import numpy as np
import pytest

from scene_to_score.cv import make_folds, merge_folds, write_folds
from scene_to_score.late import normalise
from scene_to_score.predictions import Predictions, prediction_path, save_predictions


def test_folds_partition_the_films_reproducibly(tmp_path: Path) -> None:
    movies = [str(m) for m in range(23) for _ in range(4)]  # several segments per film
    folds = make_folds(movies, 5, seed=0)
    assert sorted(m for fold in folds for m in fold) == sorted(set(movies))
    assert sorted(len(fold) for fold in folds) == [4, 4, 5, 5, 5]
    assert folds == make_folds(list(reversed(movies)), 5, seed=0)
    assert folds != make_folds(movies, 5, seed=1)
    paths = write_folds(folds, tmp_path / "cv")
    assert [p.name for p in paths] == [f"fold{k}.txt" for k in range(5)]
    assert paths[0].read_text().split() == folds[0]
    with pytest.raises(ValueError, match="at least 3"):
        make_folds(movies, 2)


def _save(preds: Path, method: str, movies: range, seed: int = 0) -> list[str]:
    ids = [f"{m}_0_0_3000@{s}" for m in movies for s in (0, 1000, 2000)]
    z = normalise(np.random.default_rng(seed).normal(size=(len(ids), 8))).astype(np.float32)
    save_predictions(prediction_path(preds, method, seed, "val", "video_only"), Predictions(ids, z))
    return ids


def test_merge_gathers_every_fold_once(tmp_path: Path) -> None:
    ids = _save(tmp_path, "run-fold0", range(0, 2)) + _save(tmp_path, "run-fold1", range(2, 3))
    ids += _save(tmp_path, "run-fold2", range(3, 5))
    merged = merge_folds(tmp_path, "run", 3, 0, "video_only")
    assert merged.segment_ids == ids and merged.z_hat.shape == (len(ids), 8)

    _save(tmp_path, "dup-fold0", range(0, 2))
    _save(tmp_path, "dup-fold1", range(1, 3))
    _save(tmp_path, "dup-fold2", range(3, 5))
    with pytest.raises(ValueError, match="already evaluated"):
        merge_folds(tmp_path, "dup", 3, 0, "video_only")


def test_cv_config_composes() -> None:
    from hydra import compose, initialize_config_dir

    configs = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        cfg = compose(config_name="cv")
    assert cfg.action == "folds" and cfg.n_folds == 5 and cfg.folds_dir == "splits/cv"

"""Evaluation: metrics on constructed cases, aggregation, baselines and the test guard (CPU)."""

from pathlib import Path

import numpy as np
import pytest

from scene_to_score.evaluate import (
    aggregate,
    evaluate,
    film_bootstrap,
    markdown,
    pairwise_cos,
    ranks,
    scores,
    write_baselines,
)
from scene_to_score.features.cache import Features, write_features, write_targets
from scene_to_score.late import normalise
from scene_to_score.predictions import (
    Predictions,
    load_predictions,
    prediction_path,
    save_predictions,
)


def unit(n: int, d: int = 16, seed: int = 0) -> np.ndarray:
    return normalise(np.random.default_rng(seed).normal(size=(n, d)))


def test_ranks_perfect_ties_and_hypotheses() -> None:
    z = unit(1000, d=32)
    np.testing.assert_array_equal(ranks(z, z), np.ones(len(z)))
    constant = np.repeat(z[:1], len(z), axis=0)
    constant_ranks = ranks(constant, z)
    assert abs(np.median(constant_ranks) - (len(z) + 1) / 2) < len(z) * 0.05

    z = z[:20].copy()
    twins = z.copy()
    twins[1] = twins[0]
    assert ranks(twins, twins)[0] == pytest.approx(1.5)
    # Two hypotheses: the right one is enough.
    both = np.stack([unit(20, d=32, seed=1), z], axis=1)
    np.testing.assert_array_equal(ranks(both, z), np.ones(20))

    targets = np.eye(2, dtype=np.float32)
    hypotheses = np.array([[[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    np.testing.assert_allclose(ranks(hypotheses, targets), [1.5, 1.5])
    np.testing.assert_allclose(ranks(hypotheses, targets, oracle=True), [1.0, 1.0])


def test_pairwise_cos_of_identical_and_opposite_rows() -> None:
    z = unit(1)
    assert pairwise_cos(np.repeat(z, 5, axis=0)) == pytest.approx(1.0)
    assert pairwise_cos(np.concatenate([z, -z])) == pytest.approx(-1.0)
    assert np.isnan(pairwise_cos(z))


def test_scores_use_the_middle_segment_and_average_per_film() -> None:
    # Film 0 has 3 clips, film 1 has 1; 3 segments per clip, only start 10 is scored.
    clips = ["0_0_0_30", "0_1_0_30", "0_2_0_30", "1_0_0_30"]
    ids = [f"{c}@{10 * s}" for c in clips for s in range(3)]
    z = unit(len(ids))
    z_hat = unit(len(ids), seed=5)
    middle = [1, 4, 7]  # film 0 right, film 1 (row 10) wrong
    z_hat[middle] = z[middle]
    out = scores(ids, z_hat, z)
    assert out["n_clips"] == 4 and out["n_films"] == 2
    assert out["r@1"] >= 0.75  # the three clips of film 0 are found first
    assert out["chance@10"] == 1.0  # fewer than 10 clips: every clip is in the top 10
    assert out["r@10_film"] == pytest.approx(1.0)
    assert 0 < out["mrr"] <= 1


def test_scores_separate_between_film_and_intra_film_candidates() -> None:
    ids = ["0_0_0_10@0", "0_1_0_10@0", "1_0_0_10@0", "1_1_0_10@0"]
    z = np.array(
        [
            [np.sqrt(3) / 2, 0.5],
            [1.0, 0.0],
            [0.5, np.sqrt(3) / 2],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )
    z_hat = z.copy()
    z_hat[0] = [1.0, 0.0]

    out = scores(ids, z_hat, z)

    assert out["r@1"] == 1.0
    assert out["intra_r@1"] == pytest.approx(0.75)
    assert out["r@10"] == out["intra_r@10"] == 1.0


def test_aggregate_and_markdown() -> None:
    rows = [
        {"method": "a", "condition": "both", "seed": s, "r@10": r, "r@1": 0.0}
        for s, r in enumerate((0.1, 0.2, 0.3))
    ] + [{"method": "b", "condition": "both", "seed": 0, "r@10": 0.5, "r@1": 0.1}]
    table = aggregate(rows)
    assert [e["method"] for e in table] == ["b", "a"]
    a = table[1]
    assert (
        a["seeds"] == 3 and a["r@10"] == pytest.approx(0.2) and a["r@10_std"] == pytest.approx(0.1)
    )
    assert "seed_std" not in a  # integers are not averaged


def _cache(root: Path, split: str, movies: range, rng: np.random.Generator) -> list[str]:
    ids = [f"{m}_{c}_0_3000@{s}" for m in movies for c in range(2) for s in (0, 1000, 2000)]
    z = normalise(rng.normal(size=(len(ids), 512)))
    video = (z[:, :32] + 0.05 * rng.normal(size=(len(ids), 32))).astype(np.float32)
    write_features(root / "video" / "tiny", split, Features(ids, video), {"encoder": "tiny"})
    write_targets(root / "music" / "clap", split, ids, z, {"encoder": "clap"})
    return ids


def _text_cache(root: Path, movies: range, rng: np.random.Generator) -> np.ndarray:
    pooled = normalise(rng.normal(size=(len(movies), 512)))
    write_features(
        root / "text" / "clap-full",
        "movies",
        Features([str(movie) for movie in movies], pooled),
        {"encoder": "clap-text"},
    )
    return pooled


def test_baselines_then_evaluation(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    features, preds = tmp_path / "features", tmp_path / "preds"
    _cache(features, "train", range(12), rng)
    _cache(features, "test", range(12, 15), rng)
    text = _text_cache(features, range(15), rng)
    (tmp_path / "val.txt").write_text("0\n1\n")
    write_baselines(preds, features, "tiny", tmp_path / "val.txt")

    random = load_predictions(prediction_path(preds, "baseline-random", 0, "val", "none"))
    assert np.allclose(np.linalg.norm(random.z_hat, axis=1), 1.0)
    mean = load_predictions(prediction_path(preds, "baseline-mean", 0, "val", "none"))
    assert {i.split("_")[0] for i in mean.segment_ids} == {"0", "1"}
    assert np.allclose(mean.z_hat, mean.z_hat[0])
    text_pred = load_predictions(prediction_path(preds, "baseline-text", 0, "val", "text_only"))
    np.testing.assert_allclose(text_pred.z_hat[0], normalise(text[:1])[0], atol=2e-3)
    nn = load_predictions(prediction_path(preds, "baseline-nn-tiny", 0, "test", "video_only"))
    assert len(nn.segment_ids) == 3 * 2 * 3

    rows, table = evaluate(preds, features, "val")
    by_method = {e["method"]: e for e in table}
    assert by_method["baseline-mean"]["pred_pairwise_cos"] == pytest.approx(1.0)
    assert set(by_method) == {
        "baseline-random",
        "baseline-mean",
        "baseline-text",
        "baseline-nn-tiny",
    }
    assert "| baseline-mean | none | 1 |" in markdown(table, "val")
    assert all(row["n_clips"] == 4 for row in rows)


def test_evaluate_a_trained_method_over_seeds(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    features, preds = tmp_path / "features", tmp_path / "preds"
    ids = _cache(features, "test", range(5), rng)
    z = np.load(features / "music" / "clap" / "test_z.npy")
    for seed in range(3):
        noisy = normalise(z + 0.5 * seed * rng.normal(size=z.shape))
        save_predictions(prediction_path(preds, "m", seed, "test", "both"), Predictions(ids, noisy))
    _, table = evaluate(preds, features, "test", methods=["m"])
    assert table[0]["seeds"] == 3 and table[0]["r@10_std"] >= 0
    with pytest.raises(FileNotFoundError):
        evaluate(preds, features, "val")
    with pytest.raises(ValueError, match="split"):
        evaluate(preds, features, "train")


def test_film_bootstrap_brackets_the_rate_and_widens_with_few_films() -> None:
    hits = np.array([1, 1, 1, 0, 0, 0, 1, 0], dtype=bool)
    films = ["a", "a", "a", "b", "b", "b", "c", "c"]
    low, high = film_bootstrap(films, hits)
    assert 0.0 <= low <= hits.mean() <= high <= 1.0 and high > low
    same = film_bootstrap(["a"] * 8, hits)
    assert same == pytest.approx((hits.mean(), hits.mean()))

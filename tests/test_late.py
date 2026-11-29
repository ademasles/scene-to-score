"""B2 tests: late fusion of predictions, on small constructed cases (CPU, tmp_path)."""

import json
from pathlib import Path

import numpy as np
import pytest

from scene_to_score.late import (
    ALPHAS,
    combine,
    load_targets,
    normalise,
    recall_at_k,
    run_seed,
    select_alpha,
)
from scene_to_score.predictions import (
    Predictions,
    load_predictions,
    prediction_path,
    save_predictions,
)

N, D = 40, 16


def unit(rows: np.ndarray) -> np.ndarray:
    return normalise(rows)


@pytest.fixture
def targets() -> np.ndarray:
    return unit(np.random.default_rng(0).normal(size=(N, D)))


def noise(seed: int) -> np.ndarray:
    return unit(np.random.default_rng(seed).normal(size=(N, D)))


def test_alpha_grid() -> None:
    assert ALPHAS[0] == 0.0 and ALPHAS[-1] == 1.0
    assert len(ALPHAS) == 11
    assert ALPHAS[3] == pytest.approx(0.3)


def test_combine_is_unit_norm_and_matches_the_endpoints(targets: np.ndarray) -> None:
    other = noise(1)
    mixed = combine(targets, other, 0.4)
    np.testing.assert_allclose(np.linalg.norm(mixed, axis=1), 1.0, atol=1e-5)
    assert mixed.dtype == np.float32
    np.testing.assert_allclose(combine(targets, other, 1.0), targets, atol=1e-6)
    np.testing.assert_allclose(combine(targets, other, 0.0), other, atol=1e-6)


def test_combine_rejects_bad_input(targets: np.ndarray) -> None:
    with pytest.raises(ValueError, match="alpha"):
        combine(targets, targets, 1.5)
    with pytest.raises(ValueError, match="arrays"):
        combine(targets, targets[:5], 0.5)


def test_combine_of_opposite_vectors_has_no_nan(targets: np.ndarray) -> None:
    assert np.isfinite(combine(targets, -targets, 0.5)).all()


def test_recall_perfect_and_constant(targets: np.ndarray) -> None:
    assert recall_at_k(targets, targets, k=1) == 1.0
    constant = np.tile(targets[:1], (N, 1))
    # The same prediction for every row ranks the true target about at random: R@10 near 10/N.
    assert recall_at_k(constant, targets, k=10) == pytest.approx(10 / N, abs=0.1)


def test_select_alpha_follows_the_better_modality(targets: np.ndarray) -> None:
    good, bad = targets, noise(2)
    alpha_video, scores = select_alpha(good, bad, targets)
    assert alpha_video >= 0.5 and scores[alpha_video] == 1.0
    alpha_text, _ = select_alpha(bad, good, targets)
    assert alpha_text <= 0.5
    assert set(scores) == set(ALPHAS)


def _write(root: Path, method: str, seed: int, split: str, ids: list[str], z: np.ndarray) -> None:
    path = prediction_path(root, method, seed, split, "both")
    save_predictions(path, Predictions(segment_ids=ids, z_hat=z.astype(np.float32)))


def _setup(tmp_path: Path, targets: np.ndarray) -> tuple[Path, Path, list[str]]:
    ids = [f"{i}_0_0_3000@0" for i in range(N)]
    features = tmp_path / "features"
    folder = features / "music" / "clap"
    folder.mkdir(parents=True)
    (folder / "val_ids.txt").write_text("".join(f"{i}\n" for i in ids))
    np.save(folder / "val_z.npy", targets)
    return tmp_path / "preds", features, ids


def test_load_targets_reorders_and_reports_missing(tmp_path: Path, targets: np.ndarray) -> None:
    _, features, ids = _setup(tmp_path, targets)
    np.testing.assert_array_equal(load_targets(features, "val", ids[::-1]), targets[::-1])
    with pytest.raises(KeyError, match="no target"):
        load_targets(features, "val", ["unknown@0"])


def test_run_seed_writes_combined_predictions(tmp_path: Path, targets: np.ndarray) -> None:
    preds, features, ids = _setup(tmp_path, targets)
    for split in ("val", "test"):
        _write(preds, "video-only", 0, split, ids, targets)  # a perfect video model
        # The text file lists the same segments in another order: they must be re-aligned.
        _write(preds, "text-only", 0, split, ids[::-1], noise(3)[::-1])
    alpha = run_seed(
        preds,
        features,
        video_method="video-only",
        text_method="text-only",
        out_method="late",
        seed=0,
    )
    assert alpha >= 0.5
    for split in ("val", "test"):
        out = load_predictions(prediction_path(preds, "late", 0, split, "both"))
        assert out.segment_ids == ids
        assert out.z_hat.shape == (N, D)
    val = load_predictions(prediction_path(preds, "late", 0, "val", "both"))
    assert recall_at_k(val.z_hat, targets, k=10) == 1.0
    out_val = prediction_path(preds, "late", 0, "val", "both")
    info = json.loads(out_val.with_name("alpha.json").read_text())
    assert info["alpha"] == alpha


def test_run_seed_skips_a_missing_test_split(tmp_path: Path, targets: np.ndarray) -> None:
    preds, features, ids = _setup(tmp_path, targets)
    _write(preds, "video-only", 0, "val", ids, targets)
    _write(preds, "text-only", 0, "val", ids, noise(4))
    run_seed(
        preds,
        features,
        video_method="video-only",
        text_method="text-only",
        out_method="late",
        seed=0,
    )
    assert prediction_path(preds, "late", 0, "val", "both").exists()
    assert not prediction_path(preds, "late", 0, "test", "both").exists()


def test_run_seed_refuses_different_segments(tmp_path: Path, targets: np.ndarray) -> None:
    preds, features, ids = _setup(tmp_path, targets)
    _write(preds, "video-only", 0, "val", ids, targets)
    _write(preds, "text-only", 0, "val", ids[:-1], noise(5)[:-1])
    with pytest.raises(ValueError, match="same segment ids"):
        run_seed(
            preds,
            features,
            video_method="video-only",
            text_method="text-only",
            out_method="late",
            seed=0,
        )


def test_run_seed_reuses_alpha_for_another_condition(tmp_path: Path, targets: np.ndarray) -> None:
    preds, features, ids = _setup(tmp_path, targets)
    shuffled = noise(7)
    for split in ("val", "test"):
        _write(preds, "video-only", 0, split, ids, targets)
        _write(preds, "text-only", 0, split, ids, noise(6))
        # The text model's shuffled predictions are another file.
        save_predictions(
            prediction_path(preds, "text-only", 0, split, "text_shuffled"),
            Predictions(segment_ids=ids, z_hat=shuffled.astype(np.float32)),
        )
    alpha = run_seed(
        preds,
        features,
        video_method="video-only",
        text_method="text-only",
        out_method="late",
        seed=0,
    )
    reused = run_seed(
        preds,
        features,
        video_method="video-only",
        text_method="text-only",
        out_method="late",
        seed=0,
        condition="text_shuffled",
        video_condition="both",
        text_condition="text_shuffled",
        reuse_alpha=True,
    )
    assert reused == alpha
    out = load_predictions(prediction_path(preds, "late", 0, "test", "text_shuffled"))
    np.testing.assert_allclose(out.z_hat, combine(targets, shuffled, alpha), atol=1e-6)

"""Training with text: movie-level bank, conditions and the text shuffle. CPU, toy data."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scene_to_score.features.cache import Features, write_features, write_targets
from scene_to_score.heads import Head
from scene_to_score.late import run_seed
from scene_to_score.predictions import load_predictions, prediction_path
from scene_to_score.train import (
    SHUFFLE_SEED,
    Predictor,
    Split,
    TextBank,
    available_conditions,
    build_fusion,
    load_texts,
    movie_of,
    predict,
    predict_condition,
    shuffled_movies,
)
from scene_to_score.train import run as train_run

D_VIDEO, D_TEXT, D_H, D_OUT = 6, 5, 8, 4
MOVIES = ["10", "20", "30", "40"]


def bank() -> TextBank:
    gen = torch.Generator().manual_seed(0)
    tokens = torch.randn(len(MOVIES), 3, D_TEXT, generator=gen).half()
    mask = torch.tensor([[True, True, True], [True, True, False]] * 2)
    return TextBank({m: i for i, m in enumerate(MOVIES)}, tokens, mask)


def split(texts: TextBank | None) -> Split:
    ids = [f"{m}_0_0_3000@{start}" for m in MOVIES for start in (0, 500)]
    gen = torch.Generator().manual_seed(1)
    n = len(ids)
    return Split(
        ids=ids,
        v_tok=torch.randn(n, 2, D_VIDEO, generator=gen),
        v_mask=torch.ones(n, 2, dtype=torch.bool),
        z=torch.nn.functional.normalize(torch.randn(n, D_OUT, generator=gen), dim=-1),
        groups=torch.arange(n) // 2,
        texts=texts,
    )


def model(name: str) -> Predictor:
    torch.manual_seed(0)
    fusion = build_fusion(name, D_VIDEO, D_TEXT, D_H)
    return Predictor(fusion, Head(D_H, D_OUT, hidden=8, dropout=0.0)).eval()


def run(m: Predictor, s: Split, condition: str, fusion: str) -> torch.Tensor:
    return predict_condition(m, s, torch.device("cpu"), 3, condition, fusion)


def test_movie_of() -> None:
    assert movie_of("746_0_4192_5407@120") == "746"


def test_shuffled_movies_is_a_reproducible_derangement() -> None:
    mapping = shuffled_movies(MOVIES * 3, seed=0)
    assert set(mapping) == set(MOVIES) == set(mapping.values())
    assert all(movie != source for movie, source in mapping.items())
    assert mapping == shuffled_movies(MOVIES, seed=0)
    assert any(shuffled_movies(MOVIES, seed=s) != mapping for s in range(1, 6))
    with pytest.raises(ValueError, match="two movies"):
        shuffled_movies(["1"], seed=0)


def test_text_bank_batch_and_missing() -> None:
    tokens, mask = bank().batch(["30", "10"])
    assert tokens.dtype == torch.float32 and tokens.shape == (2, 3, D_TEXT)
    assert mask.shape == (2, 3)
    torch.testing.assert_close(tokens[0], bank().tokens[2].float())
    with pytest.raises(KeyError, match="no text"):
        bank().batch(["99"])


def test_load_texts_reads_the_movies_split(tmp_path: Path) -> None:
    source = bank()
    features = Features(
        ids=MOVIES,
        pooled=np.zeros((len(MOVIES), 4), dtype=np.float16),
        tokens=source.tokens.numpy(),
        mask=source.mask.numpy(),
    )
    write_features(tmp_path / "text" / "clap-full", "movies", features, {"encoder": "toy"})
    loaded = load_texts(tmp_path / "text" / "clap-full")
    assert loaded.row == source.row and loaded.d_text == D_TEXT
    torch.testing.assert_close(loaded.tokens, source.tokens)


def test_text_batch_follows_the_movie_of_each_segment() -> None:
    s = split(bank())
    tokens, _ = s.text_batch([0, 1, 2])
    assert tokens is not None
    torch.testing.assert_close(tokens[0], bank().tokens[0].float())
    torch.testing.assert_close(tokens[2], bank().tokens[1].float())
    swapped, _ = s.text_batch([0], {"10": "40"})
    assert swapped is not None
    torch.testing.assert_close(swapped[0], bank().tokens[3].float())
    assert split(None).text_batch([0]) == (None, None)


def test_conditions_on_a_fusion_with_a_mask_token() -> None:
    m, s = model("mid"), split(bank())
    both = run(m, s, "both", "mid")
    video_only = run(m, s, "video_only", "mid")
    shuffled = run(m, s, "text_shuffled", "mid")
    assert both.shape == (len(s.ids), D_OUT)
    assert not torch.allclose(both, video_only)
    assert not torch.allclose(both, shuffled)
    # video_only does not depend on the texts at all.
    other = split(TextBank(bank().row, torch.randn(4, 3, D_TEXT).half(), bank().mask))
    torch.testing.assert_close(video_only, run(m, other, "video_only", "mid"))
    # shuffling is the same as feeding the swapped texts by hand.
    source = shuffled_movies([movie_of(i) for i in s.ids], SHUFFLE_SEED)
    torch.testing.assert_close(shuffled, predict(m, s, torch.device("cpu"), 3, source=source))


def test_batch_size_does_not_change_predictions() -> None:
    m, s = model("cross_attn"), split(bank())
    cpu = torch.device("cpu")
    torch.testing.assert_close(predict(m, s, cpu, 1), predict(m, s, cpu, 8), atol=1e-5, rtol=1e-4)


def test_unavailable_conditions_are_refused() -> None:
    s = split(bank())
    with pytest.raises(ValueError, match="text_only"):
        run(model("mid"), s, "text_only", "mid")
    with pytest.raises(ValueError, match="mask token"):
        run(model("text_only"), s, "video_only", "text_only")
    # the text_only model can be asked for its own condition and for shuffled texts
    run(model("text_only"), s, "text_only", "text_only")
    run(model("text_only"), s, "text_shuffled", "text_only")


def test_without_texts_the_text_conditions_are_refused() -> None:
    m, s = model("video_only"), split(None)
    run(m, s, "video_only", "video_only")
    for condition in ("both", "text_shuffled", "noyear"):
        with pytest.raises(ValueError, match="needs the text"):
            run(m, s, condition, "video_only")


def test_available_conditions_follow_the_inputs() -> None:
    assert available_conditions("video_mean", "full", "dinov2-large") == {"video_only"}
    assert "gray" in available_conditions("video_mean", "full", "dinov2-large-gray")
    assert "noyear" not in available_conditions("mid", "full", "dinov2-large")
    assert "noyear" in available_conditions("mid", "noyear", "dinov2-large")
    assert available_conditions("early", "full", "dinov2-large") == available_conditions(
        "mid", "full", "dinov2-large"
    )  # checkpoints saved before the rename


def test_load_texts_without_tokens_needs_pooled(tmp_path: Path) -> None:
    features = Features(MOVIES, np.ones((len(MOVIES), 4), dtype=np.float16) / 2, None, None)
    write_features(tmp_path, "movies", features, {"encoder": "toy"})
    with pytest.raises(ValueError, match="text_input=pooled"):
        load_texts(tmp_path)
    pooled = load_texts(tmp_path, "pooled")
    assert pooled.tokens.shape == (len(MOVIES), 1, 4) and bool(pooled.mask.all())
    with pytest.raises(ValueError, match="text_input"):
        load_texts(tmp_path, "words")


def _unit(n: int, seed: int) -> np.ndarray:
    z = np.random.default_rng(seed).normal(size=(n, 512)).astype(np.float32)
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def _caches(root: Path) -> None:
    """Video, music and text caches; like the real ones, music has no ``val`` split."""
    for split_name, movies in (("train", range(20)), ("test", range(20, 23))):
        ids = [f"{m}_{c}_0_3000@{s}" for m in movies for c in range(2) for s in (0, 1000)]
        z = _unit(len(ids), len(ids))
        tokens = z[:, None, :16].repeat(2, axis=1)
        features = Features(ids, tokens.mean(1), tokens, np.ones((len(ids), 2), dtype=bool))
        write_features(root / "video" / "tiny", split_name, features, {"encoder": "tiny"})
        write_targets(root / "music" / "clap", split_name, ids, z, {"encoder": "clap"})
    films = [str(m) for m in range(23)]
    text_tokens = _unit(len(films) * 3, 1)[:, :D_TEXT].reshape(len(films), 3, D_TEXT)
    mask = np.ones((len(films), 3), dtype=bool)
    text = Features(films, text_tokens.mean(1), text_tokens, mask)
    write_features(root / "text" / "clap-full", "movies", text, {"encoder": "toy"})


def _train(tmp_path: Path, *overrides: str) -> None:
    from hydra import compose, initialize_config_dir

    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(
            config_name="train",
            overrides=[
                f"paths.features_dir={tmp_path / 'features'}",
                f"outputs_dir={tmp_path / 'out'}",
                f"val_movies_file={tmp_path / 'none.txt'}",
                *("video_encoder=tiny", "device=cpu", "d_h=16", "hidden=16"),
                *("batch_size=16", "max_epochs=2", *overrides),
            ],
        )
    train_run(cfg)


def test_training_with_text_then_late_fusion(tmp_path: Path) -> None:
    _caches(tmp_path / "features")
    _train(tmp_path, "fusion=mid", "method=mid", "extra_conditions=[video_only,text_shuffled]")
    _train(tmp_path, "fusion=video_only", "method=video-only")
    _train(tmp_path, "fusion=text_only", "method=text-only", "extra_conditions=[text_shuffled]")
    preds = tmp_path / "out" / "preds"
    for split_name in ("val", "test"):
        for condition in ("both", "video_only", "text_shuffled"):
            assert prediction_path(preds, "mid", 0, split_name, condition).exists()
    state = torch.load(tmp_path / "out" / "ckpt" / "mid" / "seed0.pt", weights_only=False)
    assert state["config"]["fusion"] == "mid"

    def late(text_condition: str, out_condition: str, *, reuse_alpha: bool) -> float:
        return run_seed(
            preds,
            tmp_path / "features",
            video_method="video-only",
            text_method="text-only",
            out_method="late",
            seed=0,
            text_condition=text_condition,
            out_condition=out_condition,
            reuse_alpha=reuse_alpha,
        )

    alpha = late("text_only", "both", reuse_alpha=False)
    assert late("text_shuffled", "text_shuffled", reuse_alpha=True) == alpha
    out = load_predictions(prediction_path(preds, "late", 0, "test", "text_shuffled"))
    assert len(out.segment_ids) == 12


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (("fusion=video_only", "condition=text_shufled"), "unknown conditions"),
        (("fusion=video_only", "condition=text_shuffled"), "not available"),
        (("fusion=text_only", "condition=video_only"), "not available"),
        (("fusion=mid", "condition=noyear"), "not available"),
        (("fusion=video_mean", "condition=gray"), "not available"),
    ],
)
def test_bad_conditions_stop_before_training(
    tmp_path: Path, overrides: tuple[str, ...], match: str
) -> None:
    with pytest.raises(ValueError, match=match):  # no cache on disk: refused before reading it
        _train(tmp_path, *overrides)


def test_text_fusions_need_the_text_features() -> None:
    with pytest.raises(ValueError, match="needs the text"):
        build_fusion("mid", D_VIDEO, None, D_H)

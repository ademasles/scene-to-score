"""B3 tests: text in training (movie-level bank), conditions and the text shuffle. CPU, toy data."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scene_to_score.features.cache import Features, write_features
from scene_to_score.heads import Head
from scene_to_score.train import (
    Predictor,
    Split,
    TextBank,
    build_fusion,
    load_texts,
    movie_of,
    predict,
    predict_condition,
    shuffled_movies,
)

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
    return predict_condition(m, s, torch.device("cpu"), 3, condition, fusion, seed=0)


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


def test_conditions_on_a_fusion_with_null_text() -> None:
    m, s = model("early"), split(bank())
    both = run(m, s, "both", "early")
    video_only = run(m, s, "video_only", "early")
    shuffled = run(m, s, "text_shuffled", "early")
    assert both.shape == (len(s.ids), D_OUT)
    assert not torch.allclose(both, video_only)
    assert not torch.allclose(both, shuffled)
    # video_only does not depend on the texts at all.
    other = split(TextBank(bank().row, torch.randn(4, 3, D_TEXT).half(), bank().mask))
    torch.testing.assert_close(video_only, run(m, other, "video_only", "early"))
    # shuffling is the same as feeding the swapped texts by hand.
    source = shuffled_movies([movie_of(i) for i in s.ids], 0)
    torch.testing.assert_close(shuffled, predict(m, s, torch.device("cpu"), 3, source=source))


def test_batch_size_does_not_change_predictions() -> None:
    m, s = model("cross_attn"), split(bank())
    cpu = torch.device("cpu")
    torch.testing.assert_close(predict(m, s, cpu, 1), predict(m, s, cpu, 8), atol=1e-5, rtol=1e-4)


def test_unavailable_conditions_are_refused() -> None:
    s = split(bank())
    with pytest.raises(ValueError, match="text_only"):
        run(model("early"), s, "text_only", "early")
    with pytest.raises(ValueError, match="null text"):
        run(model("text_only"), s, "video_only", "text_only")
    # the text_only model can be asked for its own condition and for shuffled texts
    run(model("text_only"), s, "text_only", "text_only")
    run(model("text_only"), s, "text_shuffled", "text_only")


def test_without_texts_every_condition_is_the_same_prediction() -> None:
    m, s = model("video_only"), split(None)
    base = run(m, s, "video_only", "video_only")
    torch.testing.assert_close(base, run(m, s, "text_shuffled", "video_only"))
    torch.testing.assert_close(base, run(m, s, "both", "video_only"))


def test_text_fusions_need_the_text_features() -> None:
    with pytest.raises(ValueError, match="needs the text"):
        build_fusion("early", D_VIDEO, None, D_H)

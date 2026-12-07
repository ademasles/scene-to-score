"""Fusions: shapes, padding invariance, modality dropout and mask token, on CPU, random data."""

import pytest
import torch
from torch import Tensor

from scene_to_score.fusion import (
    FUSIONS,
    CrossAttn,
    Fusion,
    MaskToken,
    Mid,
    TextOnly,
    VideoOnly,
    build_fusion,
    masked_mean,
)

B, LV, LT, DV, DT, DH = 3, 4, 5, 12, 10, 16


def make(name: str, p_text_drop: float = 0.0) -> Fusion:
    """Small models; no dropout layers, so train() and eval() differ only by modality dropout."""
    torch.manual_seed(0)
    if name == "mid":
        return build_fusion(name, DV, DT, d_h=DH, hidden=24, p_text_drop=p_text_drop)
    if name == "cross_attn":
        return build_fusion(name, DV, DT, d_model=DH, n_heads=4, p_text_drop=p_text_drop)
    return build_fusion(name, DV, DT, d_h=DH, hidden=24)


def batch(seed: int = 0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(B, LV, DV, generator=gen)
    t = torch.randn(B, LT, DT, generator=gen)
    v_mask = torch.ones(B, LV, dtype=torch.bool)
    t_mask = torch.ones(B, LT, dtype=torch.bool)
    t_mask[1, 3:] = False  # one text shorter than the others
    t_mask[2, 2:] = False
    return v, v_mask, t, t_mask


def pad(x: Tensor, mask: Tensor, extra: int) -> tuple[Tensor, Tensor]:
    """Append ``extra`` masked tokens with large arbitrary values."""
    junk = torch.randn(x.shape[0], extra, x.shape[2]) * 100
    return torch.cat([x, junk], dim=1), torch.cat([mask, mask.new_zeros(x.shape[0], extra)], 1)


@pytest.mark.parametrize("name", FUSIONS)
def test_output_shape(name: str) -> None:
    model = make(name).eval()
    h = model(*batch())
    assert h.shape == (B, DH)
    assert model.d_h == DH
    assert torch.isfinite(h).all()


@pytest.mark.parametrize("name", FUSIONS)
def test_padding_invariance(name: str) -> None:
    model = make(name).eval()
    v, v_mask, t, t_mask = batch()
    v_pad, v_mask_pad = pad(v, v_mask, 3)
    t_pad, t_mask_pad = pad(t, t_mask, 4)
    with torch.no_grad():
        plain = model(v, v_mask, t, t_mask)
        padded = model(v_pad, v_mask_pad, t_pad, t_mask_pad)
    torch.testing.assert_close(plain, padded, atol=1e-5, rtol=1e-4)


def test_masked_mean_ignores_padding() -> None:
    x = torch.tensor([[[1.0], [3.0], [1e9]]])
    mask = torch.tensor([[True, True, False]])
    assert masked_mean(x, mask).item() == pytest.approx(2.0)


def test_unimodal_models_ignore_the_other_input() -> None:
    v, v_mask, t, t_mask = batch()
    other_v, other_t = torch.randn_like(v), torch.randn_like(t)
    video, text = make("video_only").eval(), make("text_only").eval()
    assert isinstance(video, VideoOnly) and isinstance(text, TextOnly)
    torch.testing.assert_close(video(v, v_mask, t, t_mask), video(v, v_mask, other_t, t_mask))
    torch.testing.assert_close(text(v, v_mask, t, t_mask), text(other_v, v_mask, t, t_mask))


@pytest.mark.parametrize("name", ["mid", "cross_attn"])
def test_both_inputs_matter_in_eval(name: str) -> None:
    model = make(name, p_text_drop=1.0).eval()
    v, v_mask, t, t_mask = batch()
    base = model(v, v_mask, t, t_mask)
    assert not torch.allclose(base, model(v, v_mask, torch.randn_like(t), t_mask))
    assert not torch.allclose(base, model(torch.randn_like(v), v_mask, t, t_mask))


@pytest.mark.parametrize("name", ["mid", "cross_attn"])
def test_modality_dropout_active_in_train_and_inactive_in_eval(name: str) -> None:
    model = make(name, p_text_drop=1.0)
    v, v_mask, t, t_mask = batch()
    other_t = torch.randn_like(t)
    model.train()
    # p = 1: every text is replaced by the mask token, so the text no longer matters.
    torch.testing.assert_close(model(v, v_mask, t, t_mask), model(v, v_mask, other_t, t_mask))
    model.eval()
    assert not torch.allclose(model(v, v_mask, t, t_mask), model(v, v_mask, other_t, t_mask))


@pytest.mark.parametrize("name", ["mid", "cross_attn"])
def test_video_only_condition_uses_the_mask_token(name: str) -> None:
    model = make(name, p_text_drop=1.0)
    v, v_mask, t, t_mask = batch()
    model.train()
    dropped = model(v, v_mask, t, t_mask)
    model.eval()
    forced = model(v, v_mask, t, t_mask, text_missing=True)
    torch.testing.assert_close(dropped, forced, atol=1e-5, rtol=1e-4)
    # Not the zeros of a missing input: a different vector from an all-zero text.
    zeros = model(v, v_mask, torch.zeros_like(t), t_mask)
    assert not torch.allclose(forced, zeros)


def test_text_missing_can_target_single_examples() -> None:
    model = make("mid").eval()
    v, v_mask, t, t_mask = batch()
    only_first = torch.tensor([True, False, False])
    mixed = model(v, v_mask, t, t_mask, text_missing=only_first)
    normal = model(v, v_mask, t, t_mask)
    forced = model(v, v_mask, t, t_mask, text_missing=True)
    torch.testing.assert_close(mixed[0], forced[0])
    torch.testing.assert_close(mixed[1:], normal[1:])


def test_mask_token_drop_rate_and_modes() -> None:
    torch.manual_seed(0)
    null = MaskToken(DT, p=0.3)
    null.train()
    rate = null.drop_mask(4000, torch.device("cpu"), False).float().mean().item()
    assert rate == pytest.approx(0.3, abs=0.04)
    null.eval()
    assert not null.drop_mask(4000, torch.device("cpu"), False).any()


def test_mask_token_keeps_one_valid_token_and_is_learned() -> None:
    null = MaskToken(DT, p=0.0)
    assert isinstance(null.token, torch.nn.Parameter) and null.token.requires_grad
    assert null.token.abs().sum() > 0  # never zeros
    assert "token" in null.state_dict()
    _, _, t, t_mask = batch()
    tokens, mask = null.eval()(t, t_mask, True)
    assert mask.sum(dim=1).tolist() == [1, 1, 1]
    assert mask[:, 0].all()
    torch.testing.assert_close(tokens[:, 0], null.token.expand(B, DT))


@pytest.mark.parametrize("name", ["mid", "cross_attn"])
def test_null_token_receives_gradient(name: str) -> None:
    model = make(name, p_text_drop=1.0).train()
    assert isinstance(model, Mid | CrossAttn)
    model(*batch()).pow(2).sum().backward()
    grad = model.null_text.token.grad
    assert grad is not None and grad.abs().sum() > 0


def test_cross_attention_options() -> None:
    CrossAttn(DV, DT, d_model=DH, n_heads=4, n_layers=1)
    with pytest.raises(ValueError, match="n_layers"):
        CrossAttn(DV, DT, n_layers=3)
    with pytest.raises(ValueError, match="unknown fusion"):
        build_fusion("late", DV, DT)
    assert isinstance(build_fusion("mid", DV, DT), Mid)
    assert isinstance(build_fusion("early", DV, DT), Mid)  # earlier name, for old checkpoints


@pytest.mark.parametrize("name", FUSIONS)
def test_two_epochs_reduce_the_loss(name: str) -> None:
    """A tiny cosine-loss fit on random data: each module learns and passes gradients on."""
    torch.manual_seed(0)
    n = 128
    v = torch.randn(n, LV, DV)
    t = torch.randn(n, LT, DT)
    v_mask = torch.ones(n, LV, dtype=torch.bool)
    t_mask = torch.ones(n, LT, dtype=torch.bool)
    # A target that depends on both inputs, so every model has something to learn.
    mix = v.mean(1) @ torch.randn(DV, DH) + t.mean(1) @ torch.randn(DT, DH)
    target = torch.nn.functional.normalize(mix, dim=-1)
    model = make(name, p_text_drop=0.3)
    head = torch.nn.Linear(DH, DH)
    params = [*model.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-2)
    losses = []
    for _ in range(2):
        epoch = 0.0
        for idx in torch.randperm(n).split(16):
            h = model(v[idx], v_mask[idx], t[idx], t_mask[idx])
            z = torch.nn.functional.normalize(head(h), dim=-1)
            loss = 1 - (z * target[idx]).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch += loss.item()
        losses.append(epoch)
    assert losses[1] < losses[0]
    assert all(torch.isfinite(p).all() for p in params)

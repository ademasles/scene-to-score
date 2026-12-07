"""Fusion of video tokens and text tokens into one vector ``h``.

Every module maps ``(v_tok, v_mask, t_tok, t_mask)`` to ``h`` of shape (B, d_h):

- ``v_tok`` (B, Lv, d_video) and ``v_mask`` (B, Lv): video tokens, True for a real token;
- ``t_tok`` (B, Lt, d_text) and ``t_mask`` (B, Lt): CLAP text states, True for a real token.

A missing text is never a vector of zeros: it is a learned mask token (:class:`MaskToken`),
used for modality dropout in ``train()`` and for the ``video_only`` condition at test time
(``text_missing=True``). The unimodal models are fusions that ignore one input.
"""

from typing import Any

import torch
from torch import Tensor, nn


def masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    """Mean of ``x`` (B, L, d) over its real tokens; padded values are never read."""
    keep = mask.bool()
    total = x.masked_fill(~keep.unsqueeze(-1), 0.0).sum(dim=1)
    return total / keep.sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)


class MaskToken(nn.Module):
    """Learned mask token standing in for a missing text, with modality dropout.

    The mask token lives in the text token space (``d_text``). A dropped text becomes one real
    token (the mask token) followed by masked padding, so every row keeps a valid token.
    With probability ``p`` per example, and only in ``train()``, the text is dropped.
    """

    def __init__(self, d_text: int, p: float = 0.3) -> None:
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = p
        self.token = nn.Parameter(torch.randn(d_text) * 0.02)

    def drop_mask(self, batch: int, device: torch.device, missing: bool | Tensor) -> Tensor:
        """True for the examples whose text is replaced: forced ones, plus random ones in train."""
        if isinstance(missing, Tensor):
            drop = missing.to(device=device, dtype=torch.bool)
        else:
            drop = torch.full((batch,), bool(missing), dtype=torch.bool, device=device)
        if self.training and self.p > 0.0:
            drop = drop | (torch.rand(batch, device=device) < self.p)
        return drop

    def forward(
        self, t_tok: Tensor, t_mask: Tensor, missing: bool | Tensor = False
    ) -> tuple[Tensor, Tensor]:
        drop = self.drop_mask(t_tok.shape[0], t_tok.device, missing)
        null = self.token.to(t_tok.dtype).expand_as(t_tok)
        tokens = torch.where(drop[:, None, None], null, t_tok)
        only_first = torch.zeros_like(t_mask, dtype=torch.bool)
        only_first[:, 0] = True
        mask = torch.where(drop[:, None], only_first, t_mask.bool())
        return tokens, mask


class Fusion(nn.Module):
    """Base class of the fusions. ``d_h`` is the size of the returned vector.

    ``text_missing`` (bool, or a (B,) bool tensor) forces the mask token: this is how the
    ``video_only`` condition is run on a model trained with modality dropout.
    """

    d_h: int

    def forward(
        self,
        v_tok: Tensor,
        v_mask: Tensor,
        t_tok: Tensor,
        t_mask: Tensor,
        *,
        text_missing: bool | Tensor = False,
    ) -> Tensor:
        raise NotImplementedError


def _mlp(d_in: int, d_hidden: int, d_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(d_in),
        nn.Linear(d_in, d_hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_hidden, d_out),
    )


class VideoOnly(Fusion):
    """Video tokens averaged over time, then an MLP. The text is ignored."""

    def __init__(
        self, d_video: int, d_h: int = 256, hidden: int = 512, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.mlp = _mlp(d_video, hidden, d_h, dropout)

    def forward(
        self,
        v_tok: Tensor,
        v_mask: Tensor,
        t_tok: Tensor,
        t_mask: Tensor,
        *,
        text_missing: bool | Tensor = False,
    ) -> Tensor:
        return self.mlp(masked_mean(v_tok, v_mask))


class TextOnly(Fusion):
    """Text tokens averaged over words, then an MLP. The video is ignored."""

    def __init__(
        self, d_text: int, d_h: int = 256, hidden: int = 512, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.mlp = _mlp(d_text, hidden, d_h, dropout)

    def forward(
        self,
        v_tok: Tensor,
        v_mask: Tensor,
        t_tok: Tensor,
        t_mask: Tensor,
        *,
        text_missing: bool | Tensor = False,
    ) -> Tensor:
        return self.mlp(masked_mean(t_tok, t_mask))


class Mid(Fusion):
    """Mid fusion: pooled video and pooled text concatenated, then an MLP.

    The two modalities meet after their frozen encoders, on pooled features, and before the
    trained head. The pooling is a masked mean of the tokens of each modality. Modality dropout
    replaces the text by the learned mask token.
    """

    def __init__(
        self,
        d_video: int,
        d_text: int,
        d_h: int = 256,
        hidden: int = 512,
        dropout: float = 0.0,
        p_text_drop: float = 0.3,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.null_text = MaskToken(d_text, p_text_drop)  # name kept: saved checkpoints use it
        self.mlp = _mlp(d_video + d_text, hidden, d_h, dropout)

    def forward(
        self,
        v_tok: Tensor,
        v_mask: Tensor,
        t_tok: Tensor,
        t_mask: Tensor,
        *,
        text_missing: bool | Tensor = False,
    ) -> Tensor:
        t_tok, t_mask = self.null_text(t_tok, t_mask, text_missing)
        pooled = torch.cat([masked_mean(v_tok, v_mask), masked_mean(t_tok, t_mask)], dim=-1)
        return self.mlp(pooled)


class _CrossLayer(nn.Module):
    """Pre-norm block: video queries attend to text keys and values, then a feed-forward."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
        )

    def forward(self, x: Tensor, kv: Tensor, kv_mask: Tensor) -> Tensor:
        keys = self.norm_kv(kv)
        # key_padding_mask is True where a key must be ignored.
        out, _ = self.attn(
            self.norm_q(x), keys, keys, key_padding_mask=~kv_mask, need_weights=False
        )
        x = x + out
        return x + self.ff(self.norm_ff(x))


class CrossAttn(Fusion):
    """Video tokens as queries, text tokens as keys and values (1 or 2 layers, d = 256).

    The padding of both inputs is respected: masked text tokens get no attention, and masked
    video tokens are left out of the final mean. Modality dropout uses the mask token.
    """

    def __init__(
        self,
        d_video: int,
        d_text: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_mult: int = 2,
        dropout: float = 0.0,
        p_text_drop: float = 0.3,
    ) -> None:
        super().__init__()
        if n_layers not in (1, 2):
            raise ValueError(f"n_layers must be 1 or 2, got {n_layers}")
        self.d_h = d_model
        self.null_text = MaskToken(d_text, p_text_drop)
        self.video_proj = nn.Linear(d_video, d_model)
        self.text_proj = nn.Linear(d_text, d_model)
        self.layers = nn.ModuleList(
            _CrossLayer(d_model, n_heads, ff_mult, dropout) for _ in range(n_layers)
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        v_tok: Tensor,
        v_mask: Tensor,
        t_tok: Tensor,
        t_mask: Tensor,
        *,
        text_missing: bool | Tensor = False,
    ) -> Tensor:
        t_tok, t_mask = self.null_text(t_tok, t_mask, text_missing)
        x = self.video_proj(v_tok)
        text = self.text_proj(t_tok)
        for layer in self.layers:
            x = layer(x, text, t_mask)
        return self.out_norm(masked_mean(x, v_mask))


FUSIONS = ("video_only", "text_only", "mid", "cross_attn")
# Earlier name of a fusion, still accepted so that saved checkpoints and configs load.
LEGACY_NAMES = {"early": "mid"}


def build_fusion(name: str, d_video: int, d_text: int, **kwargs: Any) -> Fusion:
    """Build a fusion by name; extra keyword arguments go to its constructor."""
    name = LEGACY_NAMES.get(name, name)
    if name == "video_only":
        return VideoOnly(d_video, **kwargs)
    if name == "text_only":
        return TextOnly(d_text, **kwargs)
    if name == "mid":
        return Mid(d_video, d_text, **kwargs)
    if name == "cross_attn":
        return CrossAttn(d_video, d_text, **kwargs)
    raise ValueError(f"unknown fusion {name!r}, expected one of {FUSIONS}")

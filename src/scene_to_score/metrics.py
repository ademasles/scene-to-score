"""Retrieval metrics shared by evaluation and training early stopping."""

import torch


def retrieval_ranks(
    z_hat: torch.Tensor,
    targets: torch.Tensor,
    target_indices: torch.Tensor | None = None,
    candidate_mask: torch.Tensor | None = None,
    *,
    oracle: bool = False,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Return 1-based average-tie ranks for each query's target.

    With multiple hypotheses, candidates are scored by their best-matching head unless
    ``oracle`` is true, in which case each query takes the best rank from any one head.
    """
    if z_hat.ndim == 2:
        z_hat = z_hat[:, None, :]
    if z_hat.ndim != 3 or targets.ndim != 2 or z_hat.shape[-1] != targets.shape[-1]:
        raise ValueError(
            f"incompatible prediction and target shapes: {z_hat.shape}, {targets.shape}"
        )
    n, m = z_hat.shape[0], targets.shape[0]
    if not n or not m:
        raise ValueError("queries and targets must be non-empty")
    if z_hat.device != targets.device:
        raise ValueError("predictions and targets must be on the same device")
    if target_indices is None:
        if n != m:
            raise ValueError("target_indices are required when query and target counts differ")
        target_indices = torch.arange(n, device=targets.device)
    else:
        target_indices = target_indices.to(device=targets.device, dtype=torch.long)
    if target_indices.shape != (n,) or (target_indices < 0).any() or (target_indices >= m).any():
        raise ValueError(f"target_indices must contain {n} valid target rows")
    if candidate_mask is not None:
        if candidate_mask.shape != (n, m) or candidate_mask.dtype != torch.bool:
            raise ValueError(f"candidate_mask must be bool with shape ({n}, {m})")
        candidate_mask = candidate_mask.to(device=targets.device)
        if not candidate_mask[torch.arange(n, device=targets.device), target_indices].all():
            raise ValueError("candidate_mask must include every query's target")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    ranks = []
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        similarities = torch.einsum("nkd,md->nkm", z_hat[start:stop], targets)
        if candidate_mask is not None:
            similarities = similarities.masked_fill(
                ~candidate_mask[start:stop, None, :], -torch.inf
            )
        query_rows = torch.arange(stop - start, device=targets.device)
        own = target_indices[start:stop]
        if oracle:
            own_scores = similarities[query_rows, :, own]
            greater = (similarities > own_scores[:, :, None]).sum(dim=-1)
            tied = (similarities == own_scores[:, :, None]).sum(dim=-1)
            ranks.append((greater + (tied + 1) / 2).min(dim=1).values)
        else:
            best = similarities.max(dim=1).values
            own_scores = best[query_rows, own]
            greater = (best > own_scores[:, None]).sum(dim=-1)
            tied = (best == own_scores[:, None]).sum(dim=-1)
            ranks.append(greater + (tied + 1) / 2)
    return torch.cat(ranks)


def recall_at_k(z_hat: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    """Recall@k using average ranks for ties, for early stopping and evaluation."""
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    ranks = retrieval_ranks(z_hat, targets)
    return float((ranks <= k).float().mean().item())

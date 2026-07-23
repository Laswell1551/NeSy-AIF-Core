"""Precision-weighted consensus with ontology-stability masking."""

from __future__ import annotations

import numpy as np


def precision_weighted_consensus(
    means: np.ndarray,
    precisions: np.ndarray,
    coupling_weights: np.ndarray | None = None,
    shared_mask: np.ndarray | None = None,
    precision_threshold: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse agent beliefs without exchanging raw observations or parameters.

    Newly expanded ontology dimensions can be masked until their precision
    exceeds `precision_threshold` for every participating agent.
    """
    means = np.asarray(means, dtype=float)
    precisions = np.asarray(precisions, dtype=float)
    if means.shape != precisions.shape or means.ndim < 2:
        raise ValueError("means and precisions must match and include agent axis")
    if np.any(precisions <= 0):
        raise ValueError("precisions must be positive")
    n_agents = means.shape[0]
    weights = (
        np.ones(n_agents, dtype=float)
        if coupling_weights is None
        else np.asarray(coupling_weights, dtype=float)
    )
    if weights.shape != (n_agents,) or np.any(weights < 0) or weights.sum() == 0:
        raise ValueError("invalid coupling_weights")
    shape = means.shape[1:]
    mask = np.ones(shape, dtype=bool) if shared_mask is None else np.broadcast_to(shared_mask, shape)
    stable = np.all(precisions >= precision_threshold, axis=0)
    active = mask & stable
    weighted_precision = precisions * weights.reshape((n_agents,) + (1,) * len(shape))
    fused_precision = weighted_precision.sum(axis=0)
    fused_mean = (weighted_precision * means).sum(axis=0) / fused_precision
    # Inactive dimensions remain local to agent 0 until the ontology stabilizes.
    fused_mean = np.where(active, fused_mean, means[0])
    fused_precision = np.where(active, fused_precision, precisions[0])
    return fused_mean, fused_precision


"""Lightweight BMR-style ontology pruning and expansion rules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BMRDecision:
    keep_mask: np.ndarray
    expand: bool
    novelty_score: float


def bmr_decision(
    relation_probability: np.ndarray,
    evidence_gain: np.ndarray,
    novelty_score: float,
    prune_probability: float = 0.08,
    prune_evidence_gain: float = 0.0,
    expansion_threshold: float = 2.5,
) -> BMRDecision:
    """Return a transparent structural decision for the shared ontology.

    This is an auditable reference rule, not the full paper training pipeline.
    """
    probability = np.asarray(relation_probability, dtype=float)
    gain = np.asarray(evidence_gain, dtype=float)
    if probability.shape != gain.shape:
        raise ValueError("relation_probability and evidence_gain must match")
    keep = (probability >= prune_probability) | (gain >= prune_evidence_gain)
    return BMRDecision(
        keep_mask=keep,
        expand=float(novelty_score) >= expansion_threshold,
        novelty_score=float(novelty_score),
    )


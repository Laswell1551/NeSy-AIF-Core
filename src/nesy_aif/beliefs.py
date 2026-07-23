"""Probabilistic knowledge-graph beliefs and local Bayesian updates."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ProbabilisticKnowledgeGraph:
    """Gaussian node beliefs plus Bernoulli relation probabilities.

    Node uncertainty is represented by diagonal precision. This compact form is
    the sufficient-statistic payload used by the collaboration module.
    """

    node_mean: np.ndarray
    node_precision: np.ndarray
    relation_probability: np.ndarray
    relation_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.node_mean = np.asarray(self.node_mean, dtype=float)
        self.node_precision = np.asarray(self.node_precision, dtype=float)
        self.relation_probability = np.asarray(
            self.relation_probability, dtype=float
        )
        if self.node_mean.shape != self.node_precision.shape:
            raise ValueError("node_mean and node_precision must have equal shapes")
        if np.any(self.node_precision <= 0):
            raise ValueError("all node precisions must be positive")
        if np.any((self.relation_probability < 0) | (self.relation_probability > 1)):
            raise ValueError("relation probabilities must lie in [0, 1]")

    def update_nodes(
        self,
        observation_mean: np.ndarray,
        observation_precision: np.ndarray,
        observed_mask: np.ndarray | None = None,
    ) -> None:
        """Fuse a diagonal-Gaussian observation with the current belief."""
        obs_mean = np.asarray(observation_mean, dtype=float)
        obs_precision = np.asarray(observation_precision, dtype=float)
        if obs_mean.shape != self.node_mean.shape or obs_precision.shape != self.node_mean.shape:
            raise ValueError("observation arrays must match the node-belief shape")
        mask = (
            np.ones_like(self.node_mean, dtype=bool)
            if observed_mask is None
            else np.broadcast_to(np.asarray(observed_mask, dtype=bool), self.node_mean.shape)
        )
        new_precision = self.node_precision + np.where(mask, obs_precision, 0.0)
        weighted_mean = self.node_precision * self.node_mean
        weighted_mean += np.where(mask, obs_precision * obs_mean, 0.0)
        self.node_mean = weighted_mean / new_precision
        self.node_precision = new_precision

    def update_relations(self, logits: np.ndarray, inertia: float = 0.7) -> None:
        """Blend predicted Bernoulli probabilities with the persistent graph."""
        predicted = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=float)))
        if predicted.shape != self.relation_probability.shape:
            raise ValueError("relation logits must match relation_probability")
        if not 0 <= inertia < 1:
            raise ValueError("inertia must lie in [0, 1)")
        self.relation_probability = (
            inertia * self.relation_probability + (1 - inertia) * predicted
        )

    def sufficient_statistics(self) -> dict[str, np.ndarray]:
        return {
            "mean": self.node_mean.copy(),
            "precision": self.node_precision.copy(),
            "relation_probability": self.relation_probability.copy(),
        }

    def expand_relation(self, name: str, prior_probability: float = 0.5) -> int:
        if not 0 < prior_probability < 1:
            raise ValueError("prior_probability must lie strictly between 0 and 1")
        self.relation_names.append(name)
        self.relation_probability = np.append(
            self.relation_probability, prior_probability
        )
        return len(self.relation_probability) - 1

    def prune_relations(self, keep_mask: np.ndarray) -> None:
        keep = np.asarray(keep_mask, dtype=bool)
        if keep.shape != self.relation_probability.shape:
            raise ValueError("keep_mask has the wrong shape")
        self.relation_probability = self.relation_probability[keep]
        if self.relation_names:
            self.relation_names = [n for n, flag in zip(self.relation_names, keep) if flag]


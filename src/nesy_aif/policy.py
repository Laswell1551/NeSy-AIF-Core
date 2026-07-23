"""Small relation-aware policy and physical action decoding."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class RelationalPolicy(nn.Module):
    """Minimal R-GCN-style policy head used for the mechanism demo."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        relation_count: int,
        action_dim: int,
    ) -> None:
        super().__init__()
        self.self_layer = nn.Linear(feature_dim, hidden_dim)
        self.relation_layers = nn.ModuleList(
            nn.Linear(feature_dim, hidden_dim, bias=False)
            for _ in range(relation_count)
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.5))

    def forward(
        self,
        node_features: torch.Tensor,
        relation_adjacency: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if relation_adjacency.ndim != 3:
            raise ValueError("relation_adjacency must have shape [R, N, N]")
        hidden = self.self_layer(node_features)
        for r, layer in enumerate(self.relation_layers):
            degree = relation_adjacency[r].sum(dim=-1, keepdim=True).clamp_min(1.0)
            message = relation_adjacency[r] @ node_features / degree
            hidden = hidden + layer(message)
        pooled = torch.tanh(hidden).mean(dim=0)
        mean = self.mean_head(pooled)
        return mean, self.log_std.expand_as(mean).clamp(-5.0, 1.0)

    def sample(
        self,
        node_features: torch.Tensor,
        relation_adjacency: torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        mean, log_std = self(node_features, relation_adjacency)
        raw = mean if deterministic else mean + log_std.exp() * torch.randn_like(mean)
        return torch.tanh(raw)


def decode_complex_action(
    action: np.ndarray,
    n_antennas: int,
    n_users: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode [Re(Wc), Im(Wc), Re(w0), Im(w0)] from a real vector."""
    action = np.asarray(action, dtype=float).reshape(-1)
    comm_size = n_antennas * n_users
    expected = 2 * comm_size + 2 * n_antennas
    if action.size != expected:
        raise ValueError(f"expected action length {expected}, received {action.size}")
    cursor = 0
    wc_real = action[cursor : cursor + comm_size].reshape(n_antennas, n_users)
    cursor += comm_size
    wc_imag = action[cursor : cursor + comm_size].reshape(n_antennas, n_users)
    cursor += comm_size
    w0_real = action[cursor : cursor + n_antennas]
    cursor += n_antennas
    w0_imag = action[cursor : cursor + n_antennas]
    return wc_real + 1j * wc_imag, w0_real + 1j * w0_imag


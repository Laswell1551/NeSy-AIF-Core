"""Deterministic synthetic mechanism demo; never manuscript evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import torch

from .active_inference import expected_free_energy, variational_free_energy
from .beliefs import ProbabilisticKnowledgeGraph
from .bmr import bmr_decision
from .collaboration import precision_weighted_consensus
from .policy import RelationalPolicy, decode_complex_action
from .shield import SafetyShield


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
)


def run_synthetic_demo(config: dict, output_dir: Path) -> dict:
    if not config.get("synthetic_demo", False):
        raise ValueError("the bundled demo requires synthetic_demo: true")
    seed = int(config["seed"])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    steps = int(config["steps"])
    state_dim = int(config["state_dim"])
    node_count = int(config["node_count"])
    relation_count = int(config["relation_count"])
    action_dim = int(config["action_dim"])
    output_dir.mkdir(parents=True, exist_ok=True)

    graph = ProbabilisticKnowledgeGraph(
        node_mean=np.zeros((node_count, state_dim)),
        node_precision=np.ones((node_count, state_dim)),
        relation_probability=np.full(relation_count, 0.5),
        relation_names=[f"relation_{i}" for i in range(relation_count)],
    )
    policy = RelationalPolicy(state_dim, 16, relation_count, action_dim)
    adjacency = torch.eye(node_count).repeat(relation_count, 1, 1)

    # One affine semantic margin and one illustrative SOC constraint.
    affine_a = np.zeros((1, action_dim))
    affine_a[0, 0] = -1.0  # x_0 >= -0.35
    affine_b = np.array([0.35])
    f = np.zeros((2, action_dim))
    f[0, 0], f[1, 1] = 1.0, 1.0
    c = np.zeros(action_dim)
    c[2] = 0.25
    shield = SafetyShield(
        power_max=float(config["power_max"]),
        affine_a=affine_a,
        affine_b=affine_b,
        soc_constraints=[(f, np.zeros(2), c, 0.85)],
    )

    vfe_values, efe_values, projection_violations = [], [], []
    projection_success = []
    for step in range(steps):
        phase = 2 * np.pi * step / max(steps - 1, 1)
        true_state = np.stack(
            [
                np.sin(phase + np.arange(node_count) * 0.15),
                np.cos(phase + np.arange(node_count) * 0.11),
                np.full(node_count, step / max(steps - 1, 1)),
                np.linspace(-0.5, 0.5, node_count),
            ],
            axis=1,
        )[:, :state_dim]
        noise_scale = 0.55 - 0.35 * step / max(steps - 1, 1)
        observation = true_state + rng.normal(0.0, noise_scale, true_state.shape)
        prior_mean = graph.node_mean.copy()
        prior_var = 1.0 / graph.node_precision
        obs_precision = np.full_like(graph.node_precision, 1.0 / noise_scale**2)
        graph.update_nodes(observation, obs_precision)
        posterior_var = 1.0 / graph.node_precision
        expected_ll = -0.5 * np.sum((observation - graph.node_mean) ** 2 / noise_scale**2)
        vfe_values.append(
            variational_free_energy(
                graph.node_mean,
                posterior_var,
                prior_mean,
                prior_var,
                expected_ll,
            )["vfe"]
        )
        graph.update_relations(rng.normal(0.3 + 0.02 * step, 0.4, relation_count))
        with torch.no_grad():
            proposal = policy.sample(
                torch.tensor(graph.node_mean, dtype=torch.float32),
                adjacency,
                deterministic=True,
            ).numpy()
        projected = shield.project(proposal)
        projection_success.append(projected.success)
        projection_violations.append(projected.max_violation)
        predicted_obs = graph.node_mean.mean(axis=0)
        efe_values.append(
            expected_free_energy(
                predicted_obs,
                np.zeros_like(predicted_obs),
                np.ones_like(predicted_obs),
                posterior_var.mean(axis=0) + 1e-6,
                0.8 * posterior_var.mean(axis=0) + 1e-6,
            )["efe"]
        )

    # Exercise physical action decoding on the final feasible action.
    communication_precoder, sensing_beam = decode_complex_action(
        projected.action, n_antennas=2, n_users=1
    )

    agent_means = np.stack([graph.node_mean, graph.node_mean + 0.08])
    agent_precisions = np.stack([graph.node_precision, 0.75 * graph.node_precision])
    consensus_mean, consensus_precision = precision_weighted_consensus(
        agent_means,
        agent_precisions,
        coupling_weights=np.array([1.0, 0.8]),
        precision_threshold=float(config["consensus_precision_threshold"]),
    )
    structural = bmr_decision(
        graph.relation_probability,
        evidence_gain=np.array([0.2, -0.1, 0.05])[:relation_count],
        novelty_score=2.7,
    )

    # Trend-shaped data are deliberately separate from the mechanism metrics.
    snr = np.linspace(-10, 25, steps)
    sss = 0.35 + 0.60 / (1 + np.exp(-(snr - 6.0) / 5.0))
    sss += rng.normal(0, 0.008, steps)
    lvr = 0.20 * np.exp(-(snr + 10) / 14) + 0.012
    lvr += rng.normal(0, 0.003, steps)
    overhead = 118 - 0.65 * (snr + 10) + rng.normal(0, 1.0, steps)
    trend_path = output_dir / "synthetic_trend.csv"
    with trend_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["synthetic_demo", "seed", "snr_db", "sss_demo", "lvr_demo", "overhead_kb_demo"]
        )
        for row in zip(snr, sss, np.clip(lvr, 0, None), overhead):
            writer.writerow([True, seed, *map(float, row)])

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45), constrained_layout=True)
    axes[0].plot(snr, sss, marker="o", markevery=4)
    axes[0].set(xlabel="Synthetic SNR (dB)", ylabel="Demo SSS")
    axes[1].plot(snr, np.clip(lvr, 0, None), marker="s", markevery=4, color="#C44E52")
    axes[1].set(xlabel="Synthetic SNR (dB)", ylabel="Demo LVR")
    axes[2].plot(snr, overhead, marker="^", markevery=4, color="#2A9D8F")
    axes[2].set(xlabel="Synthetic SNR (dB)", ylabel="Demo overhead (KB)")
    for label, axis in zip("abc", axes):
        axis.grid(alpha=0.2)
        axis.text(-0.16, 1.03, label, transform=axis.transAxes, weight="bold", fontsize=8)
    fig.suptitle("SYNTHETIC MECHANISM DEMO — NOT PAPER EVIDENCE", fontsize=9, weight="bold")
    fig.savefig(output_dir / "synthetic_demo.svg", bbox_inches="tight")
    fig.savefig(output_dir / "synthetic_demo.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "synthetic_demo.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "synthetic_demo.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "synthetic_demo": True,
        "paper_evidence": False,
        "seed": seed,
        "steps": steps,
        "projection_success_rate": float(np.mean(projection_success)),
        "maximum_post_projection_violation": float(max(projection_violations)),
        "mean_vfe": float(np.mean(vfe_values)),
        "mean_efe": float(np.mean(efe_values)),
        "consensus_mean_norm": float(np.linalg.norm(consensus_mean)),
        "consensus_precision_mean": float(np.mean(consensus_precision)),
        "bmr_expand_triggered": bool(structural.expand),
        "bmr_relations_retained": int(structural.keep_mask.sum()),
        "communication_precoder_norm": float(np.linalg.norm(communication_precoder)),
        "sensing_beam_norm": float(np.linalg.norm(sensing_beam)),
        "warning": "Synthetic mechanism check only; never use as manuscript evidence.",
    }
    with (output_dir / "synthetic_demo_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return metrics

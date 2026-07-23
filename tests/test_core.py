import numpy as np

from nesy_aif.active_inference import expected_free_energy, variational_free_energy
from nesy_aif.beliefs import ProbabilisticKnowledgeGraph
from nesy_aif.bmr import bmr_decision
from nesy_aif.collaboration import precision_weighted_consensus
from nesy_aif.policy import decode_complex_action
from nesy_aif.shield import SafetyShield


def test_belief_update_increases_precision():
    graph = ProbabilisticKnowledgeGraph(
        np.zeros((2, 2)), np.ones((2, 2)), np.array([0.5])
    )
    graph.update_nodes(np.ones((2, 2)), np.full((2, 2), 2.0))
    assert np.allclose(graph.node_precision, 3.0)
    assert np.allclose(graph.node_mean, 2.0 / 3.0)


def test_vfe_and_efe_are_computable():
    vfe = variational_free_energy(
        np.array([0.2]), np.array([0.5]), np.array([0.0]), np.array([1.0]), -0.3
    )
    efe = expected_free_energy(
        np.array([0.5]), np.array([0.0]), np.array([1.0]), np.array([1.0]), np.array([0.5])
    )
    assert vfe["complexity"] >= 0
    assert np.isfinite(vfe["vfe"])
    assert efe["information_gain"] > 0


def test_precision_weighted_consensus():
    means = np.array([[0.0, 1.0], [1.0, 3.0]])
    precisions = np.array([[1.0, 1.0], [3.0, 1.0]])
    mean, precision = precision_weighted_consensus(means, precisions)
    assert np.allclose(mean, [0.75, 2.0])
    assert np.allclose(precision, [4.0, 2.0])


def test_shield_projects_to_soc_and_power_feasible_set():
    dim = 4
    f = np.zeros((2, dim))
    f[0, 0], f[1, 1] = 1.0, 1.0
    c = np.zeros(dim)
    shield = SafetyShield(
        power_max=1.0,
        soc_constraints=[(f, np.zeros(2), c, 0.5)],
    )
    result = shield.project(np.array([2.0, 1.0, 0.2, -0.1]))
    assert result.success
    assert result.max_violation < 1e-5
    assert np.dot(result.action, result.action) <= 1.0 + 1e-5
    assert np.linalg.norm(result.action[:2]) <= 0.5 + 1e-5


def test_action_decode_and_bmr():
    wc, w0 = decode_complex_action(np.arange(8.0), n_antennas=2, n_users=1)
    assert wc.shape == (2, 1)
    assert w0.shape == (2,)
    decision = bmr_decision(
        np.array([0.01, 0.7]), np.array([-0.2, 0.1]), novelty_score=3.0
    )
    assert decision.keep_mask.tolist() == [False, True]
    assert decision.expand


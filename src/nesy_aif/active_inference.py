"""Computable VFE and EFE utilities using one consistent convention."""

from __future__ import annotations

import numpy as np


def _diag_gaussian_kl(
    q_mean: np.ndarray,
    q_var: np.ndarray,
    p_mean: np.ndarray,
    p_var: np.ndarray,
) -> float:
    q_mean, q_var, p_mean, p_var = map(
        lambda x: np.asarray(x, dtype=float), (q_mean, q_var, p_mean, p_var)
    )
    if np.any(q_var <= 0) or np.any(p_var <= 0):
        raise ValueError("variances must be positive")
    return float(
        0.5
        * np.sum(
            np.log(p_var / q_var)
            + (q_var + (q_mean - p_mean) ** 2) / p_var
            - 1.0
        )
    )


def variational_free_energy(
    posterior_mean: np.ndarray,
    posterior_var: np.ndarray,
    prior_mean: np.ndarray,
    prior_var: np.ndarray,
    expected_log_likelihood: float,
) -> dict[str, float]:
    """Return VFE = complexity - accuracy.

    The unavailable true posterior never enters this computation.
    """
    complexity = _diag_gaussian_kl(
        posterior_mean, posterior_var, prior_mean, prior_var
    )
    accuracy = float(expected_log_likelihood)
    return {
        "complexity": complexity,
        "accuracy": accuracy,
        "vfe": complexity - accuracy,
    }


def expected_free_energy(
    predicted_observation_mean: np.ndarray,
    preferred_observation_mean: np.ndarray,
    preference_precision: np.ndarray,
    predicted_state_var: np.ndarray,
    posterior_state_var_after_observation: np.ndarray,
) -> dict[str, float]:
    """Return EFE = pragmatic risk - expected information gain.

    A Gaussian quadratic preference is used for risk. Information gain is the
    entropy reduction expected after the hypothetical observation.
    """
    obs = np.asarray(predicted_observation_mean, dtype=float)
    pref = np.asarray(preferred_observation_mean, dtype=float)
    precision = np.asarray(preference_precision, dtype=float)
    prior_var = np.asarray(predicted_state_var, dtype=float)
    post_var = np.asarray(posterior_state_var_after_observation, dtype=float)
    if np.any(prior_var <= 0) or np.any(post_var <= 0):
        raise ValueError("state variances must be positive")
    risk = float(0.5 * np.sum(precision * (obs - pref) ** 2))
    information_gain = float(0.5 * np.sum(np.log(prior_var / post_var)))
    return {
        "pragmatic_risk": risk,
        "information_gain": information_gain,
        "efe": risk - information_gain,
    }


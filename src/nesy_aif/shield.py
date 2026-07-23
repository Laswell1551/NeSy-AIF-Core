"""Projection onto power, affine safety, and SOC feasible sets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class ProjectionResult:
    action: np.ndarray
    success: bool
    objective: float
    max_violation: float
    iterations: int
    message: str


class SafetyShield:
    """Euclidean action projection with explicit SOC inequalities.

    Each SOC tuple (F, g, c, d) represents
        ||F x + g||_2 <= c^T x + d.
    This is the real-coordinate form used by phase-normalized SINR constraints.
    The default SciPy backend checks the same feasible set; a production artifact
    may replace the numerical backend with a dedicated conic/differentiable layer.
    """

    def __init__(
        self,
        power_max: float,
        affine_a: np.ndarray | None = None,
        affine_b: np.ndarray | None = None,
        soc_constraints: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] | None = None,
        tolerance: float = 1e-7,
    ) -> None:
        if power_max <= 0:
            raise ValueError("power_max must be positive")
        self.power_max = float(power_max)
        self.affine_a = None if affine_a is None else np.asarray(affine_a, dtype=float)
        self.affine_b = None if affine_b is None else np.asarray(affine_b, dtype=float)
        if (self.affine_a is None) != (self.affine_b is None):
            raise ValueError("affine_a and affine_b must be supplied together")
        self.soc_constraints = soc_constraints or []
        self.tolerance = tolerance

    def violations(self, action: np.ndarray) -> np.ndarray:
        x = np.asarray(action, dtype=float)
        values = [np.dot(x, x) - self.power_max]
        if self.affine_a is not None:
            values.extend((self.affine_a @ x - self.affine_b).tolist())
        for f, g, c, d in self.soc_constraints:
            values.append(np.linalg.norm(np.asarray(f) @ x + np.asarray(g)) - (np.asarray(c) @ x + d))
        return np.asarray(values, dtype=float)

    def project(self, proposal: np.ndarray, max_iterations: int = 500) -> ProjectionResult:
        proposal = np.asarray(proposal, dtype=float).reshape(-1)
        # Start inside the power ball; the optimizer handles the remaining rules.
        norm = np.linalg.norm(proposal)
        x0 = proposal.copy()
        if norm * norm > self.power_max:
            x0 *= np.sqrt(self.power_max) / norm

        constraints: list[dict[str, object]] = [
            {"type": "ineq", "fun": lambda x: self.power_max - np.dot(x, x)}
        ]
        if self.affine_a is not None:
            for row, bound in zip(self.affine_a, self.affine_b):
                constraints.append(
                    {"type": "ineq", "fun": lambda x, a=row, b=bound: b - a @ x}
                )
        for f, g, c, d in self.soc_constraints:
            f, g, c, d = np.asarray(f), np.asarray(g), np.asarray(c), float(d)
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda x, f=f, g=g, c=c, d=d: c @ x + d - np.linalg.norm(f @ x + g),
                }
            )

        result = minimize(
            fun=lambda x: 0.5 * np.dot(x - proposal, x - proposal),
            x0=x0,
            jac=lambda x: x - proposal,
            method="SLSQP",
            constraints=constraints,
            options={"ftol": self.tolerance, "maxiter": max_iterations, "disp": False},
        )
        violation = float(max(0.0, np.max(self.violations(result.x))))
        return ProjectionResult(
            action=result.x,
            success=bool(result.success and violation <= 10 * self.tolerance),
            objective=float(result.fun),
            max_violation=violation,
            iterations=int(result.nit),
            message=str(result.message),
        )


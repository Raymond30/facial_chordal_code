"""Solve diagnostics and residual utilities."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import Mapping

import numpy as np

from sdp_preprocess.formulations import LinearEquality, PSDConstraint, ScalarVariable


@dataclass(frozen=True)
class SolveDiagnostics:
    """Comparable diagnostics returned by solver wrappers."""

    status: str
    solver_name: str | None
    objective_value: float | None
    primal_feasibility_residual: float | None
    psd_residual: float | None
    min_psd_eigenvalue: float | None
    preprocessing_time: float
    solve_time: float
    scalar_variable_count: int
    equality_constraint_count: int
    psd_cone_sizes: tuple[int, ...]
    clique_sizes: tuple[int, ...] = ()
    face_rank: int | None = None
    local_face_ranks: tuple[int, ...] = ()

    @property
    def solved(self) -> bool:
        """Return whether the solver reported an optimal or near-optimal status."""
        return self.status in {"optimal", "optimal_inaccurate"}


def equality_residual(
    equalities: tuple[LinearEquality, ...],
    scalar_values: Mapping[ScalarVariable, float],
) -> float | None:
    """Return the maximum absolute equality residual."""
    if not equalities:
        return 0.0
    if not scalar_values:
        return None

    residual = 0.0
    for equality in equalities:
        value = 0.0
        for term in equality.expression.terms:
            if term.variable not in scalar_values:
                return inf
            value += term.coefficient * scalar_values[term.variable]
        residual = max(residual, abs(value - equality.rhs))
    return float(residual)


def psd_residual(
    psd_matrices: tuple[tuple[PSDConstraint, np.ndarray], ...],
) -> tuple[float | None, float | None]:
    """Return ``(max PSD violation, minimum eigenvalue)`` for PSD blocks."""
    if not psd_matrices:
        return 0.0, None

    max_violation = 0.0
    min_eigenvalue: float | None = None
    for _, matrix in psd_matrices:
        if matrix.size == 0:
            continue
        symmetric_matrix = 0.5 * (matrix + matrix.T)
        eigenvalues = np.linalg.eigvalsh(symmetric_matrix)
        block_min = float(np.min(eigenvalues))
        min_eigenvalue = block_min if min_eigenvalue is None else min(min_eigenvalue, block_min)
        max_violation = max(max_violation, max(0.0, -block_min))
    return float(max_violation), min_eigenvalue

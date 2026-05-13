"""Validation utilities for SDP problem data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from sdp_preprocess.problem import SDPProblem


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation issue."""

    field: str
    message: str


@dataclass(frozen=True)
class ValidationResult:
    """Validation outcome for an SDP problem."""

    valid: bool
    issues: tuple[ValidationIssue, ...] = ()

    def raise_for_errors(self) -> None:
        """Raise ``ValueError`` when validation failed."""
        if self.valid:
            return
        details = "; ".join(f"{issue.field}: {issue.message}" for issue in self.issues)
        raise ValueError(f"Invalid SDP problem data: {details}")


def validate_problem(problem: SDPProblem, *, symmetry_tol: float = 1e-9) -> ValidationResult:
    """Validate dimensions, finite values, and symmetry of an SDP problem."""
    issues: list[ValidationIssue] = []

    if problem.n <= 0:
        issues.append(ValidationIssue("C", "matrix dimension must be positive."))

    if problem.m != problem.b.size:
        issues.append(ValidationIssue("b", "length must match number of constraint matrices."))

    if not np.all(np.isfinite(problem.b)):
        issues.append(ValidationIssue("b", "all entries must be finite."))

    for name, matrix in _named_matrices(problem):
        if matrix.shape != (problem.n, problem.n):
            issues.append(ValidationIssue(name, f"shape must be ({problem.n}, {problem.n})."))
        if not _sparse_data_is_finite(matrix):
            issues.append(ValidationIssue(name, "all stored entries must be finite."))
        if not _is_symmetric(matrix, tol=symmetry_tol):
            issues.append(ValidationIssue(name, f"matrix must be symmetric within {symmetry_tol:g}."))

    return ValidationResult(valid=not issues, issues=tuple(issues))


def _named_matrices(problem: SDPProblem) -> tuple[tuple[str, sparse.csr_matrix], ...]:
    return (("C", problem.C),) + tuple((f"A[{idx}]", matrix) for idx, matrix in enumerate(problem.A))


def _sparse_data_is_finite(matrix: sparse.spmatrix) -> bool:
    return bool(np.all(np.isfinite(matrix.data)))


def _is_symmetric(matrix: sparse.spmatrix, *, tol: float) -> bool:
    difference = (matrix - matrix.T).tocoo()
    if difference.nnz == 0:
        return True
    return bool(np.max(np.abs(difference.data)) <= tol)

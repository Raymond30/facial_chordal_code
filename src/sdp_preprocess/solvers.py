"""Solver wrappers for SDP formulations."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from sdp_preprocess.chordal import ChordalExtensionOptions, ChordalExtensionResult
from sdp_preprocess.diagnostics import SolveDiagnostics, equality_residual, psd_residual
from sdp_preprocess.formulations import (
    LinearExpression,
    PSDConstraint,
    SDPFormulation,
    ScalarVariable,
    SymmetricVariableBlock,
    build_chordal_only_formulation,
    build_combined_formulation,
    build_fr_only_formulation,
    build_original_formulation,
)
from sdp_preprocess.problem import MatrixLike, SDPProblem


@dataclass(frozen=True)
class CvxpySolverOptions:
    """Options for the CVXPY solver wrapper."""

    solver: str | None = None
    verbose: bool = False
    solver_kwargs: dict[str, Any] = field(default_factory=dict)
    missing_entry_value: float = np.nan


@dataclass(frozen=True)
class SDPSolveResult:
    """Result returned by solver wrappers."""

    formulation: SDPFormulation
    diagnostics: SolveDiagnostics
    recovered_X: np.ndarray | None
    scalar_values: dict[ScalarVariable, float]

    @property
    def status(self) -> str:
        """Solver status."""
        return self.diagnostics.status

    @property
    def objective_value(self) -> float | None:
        """Primal objective value reported by the solver."""
        return self.diagnostics.objective_value


def solve_original_sdp(
    problem: SDPProblem,
    options: CvxpySolverOptions | None = None,
) -> SDPSolveResult:
    """Build and solve the dense original SDP formulation."""
    start = perf_counter()
    formulation = build_original_formulation(problem)
    preprocessing_time = perf_counter() - start
    return solve_formulation(formulation, options, preprocessing_time=preprocessing_time)


def solve_fr_only_sdp(
    problem: SDPProblem,
    V: MatrixLike,
    options: CvxpySolverOptions | None = None,
    *,
    rank_tol: float = 1e-9,
) -> SDPSolveResult:
    """Build and solve the facial-reduction-only SDP formulation."""
    start = perf_counter()
    formulation = build_fr_only_formulation(problem, V, rank_tol=rank_tol)
    preprocessing_time = perf_counter() - start
    return solve_formulation(formulation, options, preprocessing_time=preprocessing_time)


def solve_chordal_only_sdp(
    problem: SDPProblem,
    options: CvxpySolverOptions | None = None,
    *,
    chordal_extension: ChordalExtensionResult | None = None,
    chordal_options: ChordalExtensionOptions | None = None,
) -> SDPSolveResult:
    """Build and solve the chordal-only SDP formulation."""
    start = perf_counter()
    formulation = build_chordal_only_formulation(
        problem,
        chordal_extension=chordal_extension,
        chordal_options=chordal_options,
    )
    preprocessing_time = perf_counter() - start
    return solve_formulation(formulation, options, preprocessing_time=preprocessing_time)


def solve_combined_sdp(
    problem: SDPProblem,
    V: MatrixLike,
    options: CvxpySolverOptions | None = None,
    *,
    chordal_extension: ChordalExtensionResult | None = None,
    chordal_options: ChordalExtensionOptions | None = None,
    rank_tol: float = 1e-9,
) -> SDPSolveResult:
    """Build and solve the combined facial-reduction plus chordal formulation."""
    start = perf_counter()
    formulation = build_combined_formulation(
        problem,
        V,
        chordal_extension=chordal_extension,
        chordal_options=chordal_options,
        rank_tol=rank_tol,
    )
    preprocessing_time = perf_counter() - start
    return solve_formulation(formulation, options, preprocessing_time=preprocessing_time)


def solve_formulation(
    formulation: SDPFormulation,
    options: CvxpySolverOptions | None = None,
    *,
    preprocessing_time: float = 0.0,
) -> SDPSolveResult:
    """Solve a solver-neutral SDP formulation with CVXPY."""
    cp = _import_cvxpy()
    opts = options or CvxpySolverOptions()
    selected_solver = _select_solver(cp, opts.solver)

    scalar_variables = {
        variable: cp.Variable(name=variable.label) for variable in formulation.scalar_variables
    }
    psd_expression_specs: list[tuple[PSDConstraint, Any]] = []
    constraints = []

    for equality in formulation.equalities:
        constraints.append(_cvxpy_linear_expression(cp, equality.expression, scalar_variables) == equality.rhs)

    for psd_constraint in formulation.psd_constraints:
        matrix_expression = _cvxpy_psd_matrix(cp, formulation, psd_constraint, scalar_variables)
        psd_expression_specs.append((psd_constraint, matrix_expression))
        constraints.append(matrix_expression >> 0)

    objective = _cvxpy_linear_expression(cp, formulation.objective, scalar_variables)
    problem = cp.Problem(cp.Minimize(objective), constraints)

    start = perf_counter()
    problem.solve(
        solver=selected_solver,
        verbose=opts.verbose,
        **opts.solver_kwargs,
    )
    solve_time = perf_counter() - start

    scalar_values = _extract_scalar_values(scalar_variables)
    recovered_X = recover_primal_matrix(
        formulation,
        scalar_values,
        missing_entry_value=opts.missing_entry_value,
    )
    psd_matrices = _extract_psd_matrix_values(psd_expression_specs)
    psd_violation, min_eigenvalue = psd_residual(psd_matrices)
    feasibility = equality_residual(formulation.equalities, scalar_values)
    solver_name = getattr(problem.solver_stats, "solver_name", selected_solver)

    diagnostics = SolveDiagnostics(
        status=str(problem.status),
        solver_name=solver_name,
        objective_value=None if problem.value is None else float(problem.value),
        primal_feasibility_residual=feasibility,
        psd_residual=psd_violation,
        min_psd_eigenvalue=min_eigenvalue,
        preprocessing_time=float(preprocessing_time),
        solve_time=float(solve_time),
        scalar_variable_count=formulation.diagnostics.scalar_variable_count,
        equality_constraint_count=formulation.diagnostics.equality_constraint_count,
        psd_cone_sizes=formulation.diagnostics.psd_cone_sizes,
        clique_sizes=formulation.diagnostics.clique_sizes,
        face_rank=formulation.diagnostics.face_rank,
        local_face_ranks=formulation.diagnostics.local_face_ranks,
    )

    return SDPSolveResult(
        formulation=formulation,
        diagnostics=diagnostics,
        recovered_X=recovered_X,
        scalar_values=scalar_values,
    )


def recover_primal_matrix(
    formulation: SDPFormulation,
    scalar_values: dict[ScalarVariable, float],
    *,
    missing_entry_value: float = np.nan,
) -> np.ndarray | None:
    """Recover dense ``X`` when represented by the formulation.

    Sparse/chordal formulations leave unrepresented entries as
    ``missing_entry_value`` because a unique dense completion is not computed.
    """
    x_block = _find_variable_block(formulation, "X", 0)
    if x_block is not None:
        return _block_value_matrix(
            x_block,
            scalar_values,
            matrix_size=formulation.source_problem.n,
            missing_entry_value=missing_entry_value,
        )

    if formulation.face_basis is None:
        return None
    r_block = _find_variable_block(formulation, "R", 0)
    if r_block is None:
        return None

    R = _block_value_matrix(r_block, scalar_values, matrix_size=r_block.matrix_size)
    if np.any(np.isnan(R)):
        return None
    return formulation.face_basis @ R @ formulation.face_basis.T


def _import_cvxpy():
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError(
            "CVXPY is required for solver wrappers. Install project dependencies with "
            "`uv pip install -e '.[test]'` or `pip install -e .`."
        ) from exc
    return cp


def _select_solver(cp, requested_solver: str | None) -> str | None:
    if requested_solver is not None:
        return requested_solver
    installed = set(cp.installed_solvers())
    if "CLARABEL" in installed:
        return "CLARABEL"
    if "SCS" in installed:
        return "SCS"
    return None


def _cvxpy_linear_expression(
    cp,
    expression: LinearExpression,
    scalar_variables: dict[ScalarVariable, Any],
):
    value: Any = cp.Constant(0.0)
    for term in expression.terms:
        value += term.coefficient * scalar_variables[term.variable]
    return value


def _cvxpy_psd_matrix(
    cp,
    formulation: SDPFormulation,
    psd_constraint: PSDConstraint,
    scalar_variables: dict[ScalarVariable, Any],
):
    if psd_constraint.variable_kind == "X" and psd_constraint.clique is not None:
        labels = psd_constraint.clique
        size = len(labels)
        block_index = psd_constraint.block_index
        kind = "X"
    else:
        block = _require_variable_block(
            formulation,
            psd_constraint.variable_kind,
            psd_constraint.block_index,
        )
        labels = tuple(range(block.matrix_size))
        size = block.matrix_size
        block_index = block.block_index
        kind = block.kind

    matrix_expression = cp.Constant(np.zeros((size, size)))
    for row_local, row_label in enumerate(labels):
        for col_local, col_label in enumerate(labels[row_local:], start=row_local):
            variable = ScalarVariable(kind, block_index, row_label, col_label)
            if variable not in scalar_variables:
                raise KeyError(
                    f"PSD constraint {psd_constraint.name} references missing variable "
                    f"{variable.label}."
                )
            basis = np.zeros((size, size))
            basis[row_local, col_local] = 1.0
            if row_local != col_local:
                basis[col_local, row_local] = 1.0
            matrix_expression += scalar_variables[variable] * basis
    return matrix_expression


def _extract_scalar_values(scalar_variables: dict[ScalarVariable, Any]) -> dict[ScalarVariable, float]:
    values: dict[ScalarVariable, float] = {}
    for variable, cvxpy_variable in scalar_variables.items():
        if cvxpy_variable.value is not None:
            values[variable] = float(cvxpy_variable.value)
    return values


def _extract_psd_matrix_values(
    psd_expression_specs: list[tuple[PSDConstraint, Any]],
) -> tuple[tuple[PSDConstraint, np.ndarray], ...]:
    matrices = []
    for psd_constraint, expression in psd_expression_specs:
        if expression.value is None:
            continue
        matrices.append((psd_constraint, np.asarray(expression.value, dtype=float)))
    return tuple(matrices)


def _find_variable_block(
    formulation: SDPFormulation,
    kind: str,
    block_index: int,
) -> SymmetricVariableBlock | None:
    for block in formulation.variable_blocks:
        if block.kind == kind and block.block_index == block_index:
            return block
    return None


def _require_variable_block(
    formulation: SDPFormulation,
    kind: str,
    block_index: int,
) -> SymmetricVariableBlock:
    block = _find_variable_block(formulation, kind, block_index)
    if block is None:
        raise KeyError(f"No variable block found for {kind}[{block_index}].")
    return block


def _block_value_matrix(
    block: SymmetricVariableBlock,
    scalar_values: dict[ScalarVariable, float],
    *,
    matrix_size: int,
    missing_entry_value: float = np.nan,
) -> np.ndarray:
    matrix = np.full((matrix_size, matrix_size), missing_entry_value, dtype=float)
    for i, j in block.entries:
        value = scalar_values.get(block.variable(i, j), missing_entry_value)
        matrix[i, j] = value
        matrix[j, i] = value
    return matrix

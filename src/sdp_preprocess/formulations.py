"""Solver-neutral SDP formulation builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import sparse

from sdp_preprocess.chordal import (
    ChordalExtensionOptions,
    ChordalExtensionResult,
    compute_chordal_extension,
)
from sdp_preprocess.facial_reduction import reduce_problem_to_face, validate_face_basis
from sdp_preprocess.problem import MatrixLike, SDPProblem
from sdp_preprocess.sparsity import SymmetricSparsityPattern, aggregate_sparsity_pattern

FormulationMode = Literal["original", "fr_only", "chordal_only", "combined"]


@dataclass(frozen=True, order=True)
class ScalarVariable:
    """A scalar upper-triangular entry in a symmetric variable block."""

    kind: str
    block_index: int
    row: int
    col: int

    def __post_init__(self) -> None:
        if self.row < 0 or self.col < 0:
            raise ValueError("Scalar variable indices must be nonnegative.")
        if self.row > self.col:
            row = self.row
            col = self.col
            object.__setattr__(self, "row", col)
            object.__setattr__(self, "col", row)

    @property
    def label(self) -> str:
        """Human-readable variable label."""
        if self.kind == "X":
            return f"X[{self.row},{self.col}]"
        return f"{self.kind}{self.block_index}[{self.row},{self.col}]"


@dataclass(frozen=True)
class ScalarTerm:
    """A scalar coefficient times a scalar variable."""

    variable: ScalarVariable
    coefficient: float


@dataclass(frozen=True)
class LinearExpression:
    """Sparse linear expression over scalar formulation variables."""

    terms: tuple[ScalarTerm, ...] = ()

    @classmethod
    def from_coefficients(
        cls,
        coefficients: dict[ScalarVariable, float],
        *,
        zero_tol: float = 0.0,
    ) -> LinearExpression:
        """Build an expression from a coefficient map."""
        merged: dict[ScalarVariable, float] = {}
        for variable, value in coefficients.items():
            merged[variable] = merged.get(variable, 0.0) + float(value)
        terms = tuple(
            ScalarTerm(variable, value)
            for variable, value in sorted(merged.items())
            if abs(value) > zero_tol
        )
        return cls(terms=terms)

    def coefficient(self, variable: ScalarVariable) -> float:
        """Return the coefficient for ``variable`` or zero if absent."""
        for term in self.terms:
            if term.variable == variable:
                return term.coefficient
        return 0.0


@dataclass(frozen=True)
class LinearEquality:
    """A linear equality constraint ``expression == rhs``."""

    name: str
    expression: LinearExpression
    rhs: float


@dataclass(frozen=True)
class SymmetricVariableBlock:
    """A symmetric matrix variable block represented by upper entries."""

    kind: str
    block_index: int
    matrix_size: int
    entries: tuple[tuple[int, int], ...]
    name: str

    def __post_init__(self) -> None:
        if self.matrix_size < 0:
            raise ValueError("matrix_size must be nonnegative.")
        normalized = tuple(sorted({_normalize_entry(i, j) for i, j in self.entries}))
        for i, j in normalized:
            if i >= self.matrix_size or j >= self.matrix_size:
                raise ValueError(f"entry ({i}, {j}) is outside block {self.name}.")
        object.__setattr__(self, "entries", normalized)

    @property
    def scalar_variables(self) -> tuple[ScalarVariable, ...]:
        """Return scalar variables in deterministic order."""
        return tuple(self.variable(i, j) for i, j in self.entries)

    @property
    def scalar_variable_count(self) -> int:
        """Number of scalar upper-triangular variables in the block."""
        return len(self.entries)

    def variable(self, i: int, j: int) -> ScalarVariable:
        """Return the scalar variable for entry ``(i, j)``."""
        entry = _normalize_entry(i, j)
        if entry not in self.entries:
            raise KeyError(f"Entry {entry} is not present in variable block {self.name}.")
        return ScalarVariable(self.kind, self.block_index, entry[0], entry[1])


@dataclass(frozen=True)
class PSDConstraint:
    """PSD cone membership for a symmetric variable block."""

    variable_kind: str
    block_index: int
    size: int
    name: str
    clique: tuple[int, ...] | None = None


@dataclass(frozen=True, eq=False)
class LocalFaceBasis:
    """Clique-local basis for ``range(P_beta V)``."""

    clique_index: int
    clique: tuple[int, ...]
    basis: np.ndarray

    @property
    def rank(self) -> int:
        """Numerical local face rank."""
        return self.basis.shape[1]


@dataclass(frozen=True)
class FormulationDiagnostics:
    """Structural diagnostics for a formulation."""

    mode: FormulationMode
    scalar_variable_count: int
    equality_constraint_count: int
    psd_cone_sizes: tuple[int, ...]
    clique_sizes: tuple[int, ...] = ()
    face_rank: int | None = None
    local_face_ranks: tuple[int, ...] = ()


@dataclass(frozen=True, eq=False)
class SDPFormulation:
    """Solver-neutral representation of an SDP formulation."""

    mode: FormulationMode
    source_problem: SDPProblem
    variable_blocks: tuple[SymmetricVariableBlock, ...]
    objective: LinearExpression
    equalities: tuple[LinearEquality, ...]
    psd_constraints: tuple[PSDConstraint, ...]
    diagnostics: FormulationDiagnostics
    chordal_extension: ChordalExtensionResult | None = None
    face_basis: np.ndarray | None = None
    local_bases: tuple[LocalFaceBasis, ...] = ()
    reduced_problem: SDPProblem | None = None

    @property
    def scalar_variables(self) -> tuple[ScalarVariable, ...]:
        """Return all scalar variables in deterministic block order."""
        variables: list[ScalarVariable] = []
        for block in self.variable_blocks:
            variables.extend(block.scalar_variables)
        return tuple(variables)


def build_original_formulation(problem: SDPProblem) -> SDPFormulation:
    """Build the dense original SDP formulation."""
    x_block = SymmetricVariableBlock(
        kind="X",
        block_index=0,
        matrix_size=problem.n,
        entries=full_symmetric_entries(problem.n),
        name="X",
    )
    objective = _matrix_expression(problem.C, x_block)
    equalities = _problem_equalities(problem, x_block)
    psd_constraints = (PSDConstraint("X", 0, problem.n, "X_psd"),)
    return _make_formulation(
        mode="original",
        problem=problem,
        variable_blocks=(x_block,),
        objective=objective,
        equalities=equalities,
        psd_constraints=psd_constraints,
    )


def build_fr_only_formulation(
    problem: SDPProblem,
    V: MatrixLike,
    *,
    rank_tol: float = 1e-9,
) -> SDPFormulation:
    """Build the facial-reduction-only formulation over ``R``."""
    basis = validate_face_basis(V, n=problem.n, rank_tol=rank_tol)
    reduced_problem = reduce_problem_to_face(problem, basis, rank_tol=rank_tol)
    r = basis.shape[1]
    r_block = SymmetricVariableBlock(
        kind="R",
        block_index=0,
        matrix_size=r,
        entries=full_symmetric_entries(r),
        name="R",
    )
    objective = _matrix_expression(reduced_problem.C, r_block)
    equalities = _problem_equalities(reduced_problem, r_block)
    psd_constraints = (PSDConstraint("R", 0, r, "R_psd"),)
    return _make_formulation(
        mode="fr_only",
        problem=problem,
        variable_blocks=(r_block,),
        objective=objective,
        equalities=equalities,
        psd_constraints=psd_constraints,
        face_basis=basis,
        reduced_problem=reduced_problem,
        face_rank=r,
    )


def build_chordal_only_formulation(
    problem: SDPProblem,
    *,
    chordal_extension: ChordalExtensionResult | None = None,
    chordal_options: ChordalExtensionOptions | None = None,
) -> SDPFormulation:
    """Build the chordal-only sparse SDP formulation."""
    extension = chordal_extension or _compute_problem_chordal_extension(problem, chordal_options)
    x_block = _x_block_from_pattern(problem.n, extension.chordal_pattern)
    objective = _matrix_expression(problem.C, x_block)
    equalities = _problem_equalities(problem, x_block)
    psd_constraints = tuple(
        PSDConstraint("X", 0, len(clique), f"X_clique[{idx}]_psd", clique=clique)
        for idx, clique in enumerate(extension.maximal_cliques)
    )
    return _make_formulation(
        mode="chordal_only",
        problem=problem,
        variable_blocks=(x_block,),
        objective=objective,
        equalities=equalities,
        psd_constraints=psd_constraints,
        chordal_extension=extension,
        clique_sizes=tuple(len(clique) for clique in extension.maximal_cliques),
    )


def build_combined_formulation(
    problem: SDPProblem,
    V: MatrixLike,
    *,
    chordal_extension: ChordalExtensionResult | None = None,
    chordal_options: ChordalExtensionOptions | None = None,
    rank_tol: float = 1e-9,
) -> SDPFormulation:
    """Build the combined facial-reduction plus chordal formulation."""
    basis = validate_face_basis(V, n=problem.n, rank_tol=rank_tol)
    extension = chordal_extension or _compute_problem_chordal_extension(problem, chordal_options)
    x_block = _x_block_from_pattern(problem.n, extension.chordal_pattern)

    local_bases = tuple(
        compute_local_face_basis(basis, clique, clique_index=idx, rank_tol=rank_tol)
        for idx, clique in enumerate(extension.maximal_cliques)
    )
    r_blocks = tuple(
        SymmetricVariableBlock(
            kind="R",
            block_index=local.clique_index,
            matrix_size=local.rank,
            entries=full_symmetric_entries(local.rank),
            name=f"R[{local.clique_index}]",
        )
        for local in local_bases
        if local.rank > 0
    )
    r_block_by_index = {block.block_index: block for block in r_blocks}

    objective = _matrix_expression(problem.C, x_block)
    equalities = list(_problem_equalities(problem, x_block))
    for local in local_bases:
        r_block = r_block_by_index.get(local.clique_index)
        equalities.extend(_local_face_equalities(local, x_block, r_block))

    psd_constraints = tuple(
        PSDConstraint("R", block.block_index, block.matrix_size, f"{block.name}_psd", clique=None)
        for block in r_blocks
    )

    return _make_formulation(
        mode="combined",
        problem=problem,
        variable_blocks=(x_block, *r_blocks),
        objective=objective,
        equalities=tuple(equalities),
        psd_constraints=psd_constraints,
        chordal_extension=extension,
        face_basis=basis,
        local_bases=local_bases,
        face_rank=basis.shape[1],
        clique_sizes=tuple(len(clique) for clique in extension.maximal_cliques),
        local_face_ranks=tuple(local.rank for local in local_bases),
    )


def compute_local_face_basis(
    V: np.ndarray,
    clique: tuple[int, ...],
    *,
    clique_index: int = 0,
    rank_tol: float = 1e-9,
) -> LocalFaceBasis:
    """Compute an orthonormal basis for ``range(P_clique V)``."""
    W = V[np.array(clique, dtype=int), :]
    if W.size == 0:
        local_basis = np.zeros((len(clique), 0))
    else:
        U, singular_values, _ = np.linalg.svd(W, full_matrices=False)
        if singular_values.size == 0 or singular_values[0] == 0.0:
            rank = 0
        else:
            threshold = rank_tol * max(W.shape) * singular_values[0]
            rank = int(np.count_nonzero(singular_values > threshold))
        local_basis = U[:, :rank]
    return LocalFaceBasis(clique_index=clique_index, clique=tuple(clique), basis=local_basis)


def full_symmetric_entries(n: int) -> tuple[tuple[int, int], ...]:
    """Return all upper-triangular entries for an ``n``-by-``n`` matrix."""
    if n < 0:
        raise ValueError("n must be nonnegative.")
    return tuple((i, j) for i in range(n) for j in range(i, n))


def upper_triangular_coefficients(
    matrix: sparse.spmatrix,
    *,
    zero_tol: float = 0.0,
) -> dict[tuple[int, int], float]:
    """Return coefficients for upper-triangular symmetric variables.

    For off-diagonal entries this accumulates both ``A_ij`` and ``A_ji``. For
    symmetric data, that is the required factor of two in ``<A, X>``.
    """
    coefficients: dict[tuple[int, int], float] = {}
    coo = matrix.tocoo()
    for row, col, value in zip(coo.row, coo.col, coo.data, strict=True):
        if abs(value) <= zero_tol:
            continue
        entry = _normalize_entry(int(row), int(col))
        coefficients[entry] = coefficients.get(entry, 0.0) + float(value)
    return {entry: value for entry, value in coefficients.items() if abs(value) > zero_tol}


def _make_formulation(
    *,
    mode: FormulationMode,
    problem: SDPProblem,
    variable_blocks: tuple[SymmetricVariableBlock, ...],
    objective: LinearExpression,
    equalities: tuple[LinearEquality, ...],
    psd_constraints: tuple[PSDConstraint, ...],
    chordal_extension: ChordalExtensionResult | None = None,
    face_basis: np.ndarray | None = None,
    local_bases: tuple[LocalFaceBasis, ...] = (),
    reduced_problem: SDPProblem | None = None,
    face_rank: int | None = None,
    clique_sizes: tuple[int, ...] = (),
    local_face_ranks: tuple[int, ...] = (),
) -> SDPFormulation:
    scalar_variable_count = sum(block.scalar_variable_count for block in variable_blocks)
    diagnostics = FormulationDiagnostics(
        mode=mode,
        scalar_variable_count=scalar_variable_count,
        equality_constraint_count=len(equalities),
        psd_cone_sizes=tuple(constraint.size for constraint in psd_constraints),
        clique_sizes=clique_sizes,
        face_rank=face_rank,
        local_face_ranks=local_face_ranks,
    )
    return SDPFormulation(
        mode=mode,
        source_problem=problem,
        variable_blocks=variable_blocks,
        objective=objective,
        equalities=equalities,
        psd_constraints=psd_constraints,
        diagnostics=diagnostics,
        chordal_extension=chordal_extension,
        face_basis=face_basis,
        local_bases=local_bases,
        reduced_problem=reduced_problem,
    )


def _compute_problem_chordal_extension(
    problem: SDPProblem,
    options: ChordalExtensionOptions | None,
) -> ChordalExtensionResult:
    pattern = aggregate_sparsity_pattern(problem)
    return compute_chordal_extension(pattern, options)


def _x_block_from_pattern(n: int, pattern: SymmetricSparsityPattern) -> SymmetricVariableBlock:
    return SymmetricVariableBlock(
        kind="X",
        block_index=0,
        matrix_size=n,
        entries=pattern.upper_entries,
        name="X",
    )


def _problem_equalities(
    problem: SDPProblem,
    variable_block: SymmetricVariableBlock,
) -> tuple[LinearEquality, ...]:
    return tuple(
        LinearEquality(
            name=f"constraint[{idx}]",
            expression=_matrix_expression(matrix, variable_block),
            rhs=float(problem.b[idx]),
        )
        for idx, matrix in enumerate(problem.A)
    )


def _matrix_expression(
    matrix: sparse.spmatrix,
    variable_block: SymmetricVariableBlock,
) -> LinearExpression:
    allowed_entries = set(variable_block.entries)
    coefficients: dict[ScalarVariable, float] = {}
    for entry, value in upper_triangular_coefficients(matrix).items():
        if entry not in allowed_entries:
            raise ValueError(
                f"Matrix support entry {entry} is missing from variable block {variable_block.name}."
            )
        coefficients[variable_block.variable(*entry)] = value
    return LinearExpression.from_coefficients(coefficients)


def _local_face_equalities(
    local: LocalFaceBasis,
    x_block: SymmetricVariableBlock,
    r_block: SymmetricVariableBlock | None,
) -> tuple[LinearEquality, ...]:
    equalities: list[LinearEquality] = []
    for local_i, global_i in enumerate(local.clique):
        for local_j, global_j in enumerate(local.clique[local_i:], start=local_i):
            coefficients = {x_block.variable(global_i, global_j): 1.0}
            if r_block is not None:
                for entry, value in _local_face_entry_coefficients(
                    local.basis,
                    local_i,
                    local_j,
                ).items():
                    coefficients[r_block.variable(*entry)] = -value
            equalities.append(
                LinearEquality(
                    name=f"local_face[{local.clique_index}]({global_i},{global_j})",
                    expression=LinearExpression.from_coefficients(coefficients),
                    rhs=0.0,
                )
            )
    return tuple(equalities)


def _local_face_entry_coefficients(
    basis: np.ndarray,
    row: int,
    col: int,
) -> dict[tuple[int, int], float]:
    rank = basis.shape[1]
    coefficients: dict[tuple[int, int], float] = {}
    for p in range(rank):
        for q in range(p, rank):
            if p == q:
                value = basis[row, p] * basis[col, p]
            else:
                value = basis[row, p] * basis[col, q] + basis[row, q] * basis[col, p]
            if value != 0.0:
                coefficients[(p, q)] = float(value)
    return coefficients


def _normalize_entry(i: int, j: int) -> tuple[int, int]:
    i = int(i)
    j = int(j)
    if i <= j:
        return (i, j)
    return (j, i)

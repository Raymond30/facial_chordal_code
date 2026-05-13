"""Facial reduction interface and reduced SDP construction."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from scipy import sparse

from sdp_preprocess.problem import MatrixLike, SDPProblem

FacialReductionMode = Literal["identity", "given", "matlab_frlib"]


@dataclass(frozen=True)
class FacialReductionOptions:
    """Options for facial reduction."""

    mode: FacialReductionMode = "identity"
    V: MatrixLike | None = None
    rank_tol: float = 1e-9
    matlab_options: object | None = None


@dataclass(frozen=True)
class FacialReductionDiagnostics:
    """Diagnostics returned by facial reduction."""

    mode: str
    status: str
    message: str
    preprocessing_time: float
    face_rank: int
    rank_tol: float


@dataclass(frozen=True)
class FacialReductionResult:
    """Facial reduction output and reduced SDP data."""

    V: np.ndarray
    face_rank: int
    exposing_vectors: tuple[np.ndarray, ...]
    diagnostics: FacialReductionDiagnostics
    reduced_problem: SDPProblem


def apply_facial_reduction(
    problem: SDPProblem,
    options: FacialReductionOptions | None = None,
) -> FacialReductionResult:
    """Apply facial reduction according to ``options``.

    ``identity`` mode is a no-op. ``given`` mode uses a user-supplied basis
    matrix ``V``. ``matlab_frlib`` mode delegates to the optional MATLAB/FRlib
    bridge.
    """
    opts = options or FacialReductionOptions()
    if opts.rank_tol < 0.0:
        raise ValueError("rank_tol must be nonnegative.")

    start = perf_counter()
    exposing_vectors: tuple[np.ndarray, ...] = ()

    if opts.mode == "identity":
        V = np.eye(problem.n)
        status = "success"
        message = "Identity facial reduction used; problem data unchanged."
    elif opts.mode == "given":
        if opts.V is None:
            raise ValueError("FacialReductionOptions.V is required for mode='given'.")
        V = validate_face_basis(opts.V, n=problem.n, rank_tol=opts.rank_tol)
        status = "success"
        message = "Used supplied face basis."
    elif opts.mode == "matlab_frlib":
        from sdp_preprocess.matlab_frlib import MatlabFRLibOptions, run_matlab_frlib

        matlab_options = opts.matlab_options or MatlabFRLibOptions()
        matlab_result = run_matlab_frlib(problem, matlab_options)
        V = validate_face_basis(matlab_result.V, n=problem.n, rank_tol=opts.rank_tol)
        exposing_vectors = matlab_result.exposing_vectors
        status = matlab_result.status
        message = matlab_result.message
    else:
        raise ValueError(f"Unsupported facial reduction mode: {opts.mode!r}.")

    reduced_problem = reduce_problem_to_face(problem, V, rank_tol=opts.rank_tol)
    elapsed = perf_counter() - start
    diagnostics = FacialReductionDiagnostics(
        mode=opts.mode,
        status=status,
        message=message,
        preprocessing_time=elapsed,
        face_rank=V.shape[1],
        rank_tol=opts.rank_tol,
    )

    return FacialReductionResult(
        V=V,
        face_rank=V.shape[1],
        exposing_vectors=exposing_vectors,
        diagnostics=diagnostics,
        reduced_problem=reduced_problem,
    )


def reduce_problem_to_face(
    problem: SDPProblem,
    V: MatrixLike,
    *,
    rank_tol: float = 1e-9,
) -> SDPProblem:
    """Build the FR-only reduced SDP with ``X = V R V.T``."""
    basis = validate_face_basis(V, n=problem.n, rank_tol=rank_tol)
    reduced_matrices = tuple(_project_symmetric_matrix(matrix, basis) for matrix in problem.matrices())
    metadata = dict(problem.metadata)
    metadata.update(
        {
            "parent_problem": problem.name,
            "face_rank": basis.shape[1],
            "reduction": "facial_reduction_basis",
        }
    )

    return SDPProblem(
        C=reduced_matrices[0],
        A=reduced_matrices[1:],
        b=problem.b.copy(),
        name=f"{problem.name}_fr_r{basis.shape[1]}",
        metadata=metadata,
    )


def validate_face_basis(
    V: MatrixLike,
    *,
    n: int,
    rank_tol: float = 1e-9,
) -> np.ndarray:
    """Validate and return a dense full-column-rank face basis."""
    basis = V.toarray().astype(float) if sparse.issparse(V) else np.asarray(V, dtype=float)
    if basis.ndim != 2:
        raise ValueError("Face basis V must be a 2D matrix.")
    if basis.shape[0] != n:
        raise ValueError(f"Face basis V must have {n} rows; got {basis.shape[0]}.")
    if basis.shape[1] == 0:
        raise ValueError("Face basis V must have at least one column.")
    if not np.all(np.isfinite(basis)):
        raise ValueError("Face basis V must contain only finite entries.")

    rank = numerical_rank(basis, rank_tol=rank_tol)
    if rank != basis.shape[1]:
        raise ValueError(
            f"Face basis V must have full column rank; rank {rank} < {basis.shape[1]}."
        )
    return basis


def numerical_rank(matrix: np.ndarray, *, rank_tol: float = 1e-9) -> int:
    """Compute numerical matrix rank with the project tolerance convention."""
    if matrix.size == 0:
        return 0
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if singular_values.size == 0:
        return 0
    threshold = rank_tol * max(matrix.shape) * singular_values[0]
    return int(np.count_nonzero(singular_values > threshold))


def _project_symmetric_matrix(matrix: sparse.spmatrix, V: np.ndarray) -> sparse.csr_matrix:
    projected = V.T @ matrix.toarray() @ V
    projected = _symmetrize(projected)
    return sparse.csr_matrix(projected)


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)

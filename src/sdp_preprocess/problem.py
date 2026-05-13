"""Core data structures for semidefinite programs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse

MatrixLike = np.ndarray | sparse.spmatrix | Sequence[Sequence[float]]


def as_square_csr(matrix: MatrixLike, *, name: str) -> sparse.csr_matrix:
    """Convert a matrix-like object to a floating-point square CSR matrix."""
    if sparse.issparse(matrix):
        csr = matrix.tocsr().astype(float)
    else:
        array = np.asarray(matrix, dtype=float)
        if array.ndim != 2:
            raise ValueError(f"{name} must be a 2D matrix.")
        csr = sparse.csr_matrix(array)

    if csr.ndim != 2 or csr.shape[0] != csr.shape[1]:
        raise ValueError(f"{name} must be square; got shape {csr.shape}.")
    return csr


def _as_float_vector(values: Iterable[float], *, name: str) -> np.ndarray:
    vector = np.asarray(list(values), dtype=float)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector.")
    return vector


@dataclass(frozen=True)
class SDPProblem:
    """Problem data for a primal SDP.

    The represented problem is

        min_X <C, X>
        s.t.  <A_i, X> = b_i, i = 1, ..., m
              X in S_+^n.

    Matrices are stored as scipy CSR matrices. Validation is available through
    :func:`sdp_preprocess.validation.validate_problem`.
    """

    C: MatrixLike
    A: Sequence[MatrixLike]
    b: Iterable[float]
    name: str = "sdp"
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        C = as_square_csr(self.C, name="C")
        A = tuple(as_square_csr(matrix, name=f"A[{idx}]") for idx, matrix in enumerate(self.A))
        b = _as_float_vector(self.b, name="b")

        if len(A) != b.size:
            raise ValueError(f"Expected len(A) == len(b), got {len(A)} and {b.size}.")

        for idx, matrix in enumerate(A):
            if matrix.shape != C.shape:
                raise ValueError(
                    f"A[{idx}] shape {matrix.shape} does not match C shape {C.shape}."
                )

        object.__setattr__(self, "C", C)
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def n(self) -> int:
        """PSD matrix dimension."""
        return self.C.shape[0]

    @property
    def m(self) -> int:
        """Number of equality constraints."""
        return len(self.A)

    def matrices(self) -> tuple[sparse.csr_matrix, ...]:
        """Return all problem matrices as ``(C, *A)``."""
        return (self.C, *self.A)

    def dense_C(self) -> np.ndarray:
        """Return the objective matrix as a dense array."""
        return self.C.toarray()

    def dense_A(self) -> tuple[np.ndarray, ...]:
        """Return constraint matrices as dense arrays."""
        return tuple(matrix.toarray() for matrix in self.A)

    @staticmethod
    def inner_product(left: MatrixLike, right: MatrixLike) -> float:
        """Compute the trace inner product ``<left, right>``.

        This uses the full matrix representation. If later modules use
        upper-triangular scalar variables, they should preserve the equivalent
        off-diagonal factor of two there.
        """
        left_csr = as_square_csr(left, name="left")
        right_csr = as_square_csr(right, name="right")
        if left_csr.shape != right_csr.shape:
            raise ValueError(
                f"Inner product shape mismatch: {left_csr.shape} vs {right_csr.shape}."
            )
        return float(left_csr.multiply(right_csr).sum())

    def constraint_values(self, X: MatrixLike) -> np.ndarray:
        """Evaluate ``<A_i, X>`` for all equality constraints."""
        X_csr = as_square_csr(X, name="X")
        if X_csr.shape != self.C.shape:
            raise ValueError(f"X shape {X_csr.shape} does not match problem shape {self.C.shape}.")
        return np.array([self.inner_product(matrix, X_csr) for matrix in self.A])

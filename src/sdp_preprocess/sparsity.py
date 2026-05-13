"""Sparsity pattern utilities for symmetric SDP data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import sparse

from sdp_preprocess.problem import SDPProblem

PatternEntry = tuple[int, int]


@dataclass(frozen=True)
class SymmetricSparsityPattern:
    """Upper-triangular representation of a symmetric sparsity pattern."""

    n: int
    entries: frozenset[PatternEntry]

    def __post_init__(self) -> None:
        if self.n <= 0:
            raise ValueError(f"n must be positive; got {self.n}.")

        normalized = frozenset(_normalize_entry(i, j, n=self.n) for i, j in self.entries)
        object.__setattr__(self, "entries", normalized)

    @classmethod
    def from_edges(
        cls,
        n: int,
        edges: Iterable[tuple[int, int]],
        *,
        include_diagonal: bool = True,
    ) -> SymmetricSparsityPattern:
        """Build a symmetric pattern from undirected off-diagonal edges."""
        entries = {_normalize_entry(i, j, n=n) for i, j in edges}
        if include_diagonal:
            entries.update((idx, idx) for idx in range(n))
        return cls(n=n, entries=frozenset(entries))

    @property
    def diagonal_entries(self) -> tuple[PatternEntry, ...]:
        """Return all diagonal entries."""
        return tuple((idx, idx) for idx in range(self.n))

    @property
    def off_diagonal_edges(self) -> tuple[PatternEntry, ...]:
        """Return sorted undirected off-diagonal edges as ``i < j`` pairs."""
        return tuple(sorted(entry for entry in self.entries if entry[0] != entry[1]))

    @property
    def upper_entries(self) -> tuple[PatternEntry, ...]:
        """Return sorted upper-triangular entries in the pattern."""
        return tuple(sorted(self.entries))

    @property
    def nnz_upper(self) -> int:
        """Number of represented upper-triangular entries."""
        return len(self.entries)

    @property
    def edge_count(self) -> int:
        """Number of off-diagonal graph edges."""
        return len(self.off_diagonal_edges)

    def contains(self, i: int, j: int) -> bool:
        """Return whether entry ``(i, j)`` is in the symmetric pattern."""
        return _normalize_entry(i, j, n=self.n) in self.entries

    def with_edges(self, edges: Iterable[tuple[int, int]]) -> SymmetricSparsityPattern:
        """Return a new pattern with additional undirected edges."""
        entries = set(self.entries)
        entries.update(_normalize_entry(i, j, n=self.n) for i, j in edges)
        return SymmetricSparsityPattern(n=self.n, entries=frozenset(entries))

    def adjacency_sets(self) -> tuple[frozenset[int], ...]:
        """Return undirected graph adjacency sets without diagonal self-loops."""
        neighbors: list[set[int]] = [set() for _ in range(self.n)]
        for i, j in self.off_diagonal_edges:
            neighbors[i].add(j)
            neighbors[j].add(i)
        return tuple(frozenset(items) for items in neighbors)

    def to_adjacency_matrix(self, *, include_diagonal: bool = False) -> sparse.csr_matrix:
        """Return the pattern graph as a symmetric CSR adjacency matrix."""
        rows: list[int] = []
        cols: list[int] = []
        data: list[int] = []

        for i, j in self.off_diagonal_edges:
            rows.extend((i, j))
            cols.extend((j, i))
            data.extend((1, 1))

        if include_diagonal:
            for idx in range(self.n):
                rows.append(idx)
                cols.append(idx)
                data.append(1)

        return sparse.csr_matrix((data, (rows, cols)), shape=(self.n, self.n), dtype=int)


def aggregate_sparsity_pattern(
    problem: SDPProblem,
    *,
    nonzero_tol: float = 0.0,
) -> SymmetricSparsityPattern:
    """Construct the aggregate sparsity pattern from ``C`` and all ``A_i``.

    All diagonal entries are included, even when absent from the stored support.
    Off-diagonal entries are treated as undirected graph edges.
    """
    entries = {(idx, idx) for idx in range(problem.n)}
    for matrix in problem.matrices():
        entries.update(matrix_support_entries(matrix, nonzero_tol=nonzero_tol))
    return SymmetricSparsityPattern(n=problem.n, entries=frozenset(entries))


def matrix_support_entries(
    matrix: sparse.spmatrix,
    *,
    nonzero_tol: float = 0.0,
) -> frozenset[PatternEntry]:
    """Return upper-triangular support entries for a sparse matrix."""
    if nonzero_tol < 0.0:
        raise ValueError("nonzero_tol must be nonnegative.")

    coo = matrix.tocoo()
    entries: set[PatternEntry] = set()
    for row, col, value in zip(coo.row, coo.col, coo.data, strict=True):
        if np.abs(value) <= nonzero_tol:
            continue
        entries.add(_normalize_entry(int(row), int(col), n=matrix.shape[0]))
    return frozenset(entries)


def _normalize_entry(i: int, j: int, *, n: int) -> PatternEntry:
    i = int(i)
    j = int(j)
    if i < 0 or j < 0 or i >= n or j >= n:
        raise ValueError(f"entry ({i}, {j}) is outside a {n}-by-{n} matrix.")
    if i <= j:
        return (i, j)
    return (j, i)

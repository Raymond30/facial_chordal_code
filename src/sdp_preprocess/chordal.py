"""Heuristic chordal extension for aggregate SDP sparsity graphs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from sdp_preprocess.sparsity import PatternEntry, SymmetricSparsityPattern

OrderingMethod = Literal["natural", "min_degree"]


@dataclass(frozen=True)
class ChordalExtensionOptions:
    """Options for heuristic chordal extension."""

    ordering: OrderingMethod = "min_degree"
    verify_chordal: bool = True


@dataclass(frozen=True)
class ChordalExtensionDiagnostics:
    """Summary diagnostics for a chordal extension."""

    ordering: str
    original_edge_count: int
    chordal_edge_count: int
    fill_edge_count: int
    clique_sizes: tuple[int, ...]
    is_chordal: bool | None


@dataclass(frozen=True)
class ChordalExtensionResult:
    """Result of a heuristic chordal extension."""

    original_pattern: SymmetricSparsityPattern
    chordal_pattern: SymmetricSparsityPattern
    fill_edges: tuple[PatternEntry, ...]
    maximal_cliques: tuple[tuple[int, ...], ...]
    elimination_order: tuple[int, ...]
    diagnostics: ChordalExtensionDiagnostics


def compute_chordal_extension(
    pattern: SymmetricSparsityPattern,
    options: ChordalExtensionOptions | None = None,
) -> ChordalExtensionResult:
    """Compute a heuristic chordal extension and maximal cliques.

    The current implementation uses either natural ordering or a practical
    dynamic min-degree elimination heuristic. It does not solve the NP-hard
    globally minimum-fill chordal completion problem.
    """
    opts = options or ChordalExtensionOptions()
    if opts.ordering not in ("natural", "min_degree"):
        raise ValueError(f"Unsupported chordal ordering: {opts.ordering!r}.")

    adjacency = _mutable_adjacency(pattern)
    remaining = set(range(pattern.n))
    fill_edges: set[PatternEntry] = set()
    clique_candidates: list[tuple[int, ...]] = []
    elimination_order: list[int] = []
    natural_order = list(range(pattern.n))

    while remaining:
        vertex = (
            natural_order[len(elimination_order)]
            if opts.ordering == "natural"
            else _select_min_degree_vertex(adjacency, remaining)
        )
        if vertex not in remaining:
            raise ValueError("Natural elimination order contained a duplicate vertex.")

        later_neighbors = sorted(adjacency[vertex] & remaining - {vertex})
        clique_candidates.append(tuple(sorted((vertex, *later_neighbors))))
        elimination_order.append(vertex)

        for left, right in combinations(later_neighbors, 2):
            if right not in adjacency[left]:
                edge = _edge(left, right)
                fill_edges.add(edge)
                adjacency[left].add(right)
                adjacency[right].add(left)

        remaining.remove(vertex)

    chordal_pattern = pattern.with_edges(fill_edges)
    maximal_cliques = _maximal_cliques(clique_candidates)
    verified = is_chordal(chordal_pattern) if opts.verify_chordal else None

    diagnostics = ChordalExtensionDiagnostics(
        ordering=opts.ordering,
        original_edge_count=pattern.edge_count,
        chordal_edge_count=chordal_pattern.edge_count,
        fill_edge_count=len(fill_edges),
        clique_sizes=tuple(len(clique) for clique in maximal_cliques),
        is_chordal=verified,
    )

    return ChordalExtensionResult(
        original_pattern=pattern,
        chordal_pattern=chordal_pattern,
        fill_edges=tuple(sorted(fill_edges)),
        maximal_cliques=maximal_cliques,
        elimination_order=tuple(elimination_order),
        diagnostics=diagnostics,
    )


def is_chordal(pattern: SymmetricSparsityPattern) -> bool:
    """Return whether a symmetric sparsity graph is chordal."""
    adjacency = pattern.adjacency_sets()
    ordering = tuple(reversed(_maximum_cardinality_search(adjacency)))
    return _is_perfect_elimination_order(adjacency, ordering)


def _mutable_adjacency(pattern: SymmetricSparsityPattern) -> list[set[int]]:
    neighbors = [set(items) for items in pattern.adjacency_sets()]
    return neighbors


def _select_min_degree_vertex(adjacency: list[set[int]], remaining: set[int]) -> int:
    return min(remaining, key=lambda vertex: (len(adjacency[vertex] & remaining), vertex))


def _maximum_cardinality_search(adjacency: tuple[frozenset[int], ...]) -> tuple[int, ...]:
    weights = [0] * len(adjacency)
    remaining = set(range(len(adjacency)))
    ordering: list[int] = []

    while remaining:
        vertex = min(remaining, key=lambda item: (-weights[item], item))
        ordering.append(vertex)
        remaining.remove(vertex)
        for neighbor in adjacency[vertex] & remaining:
            weights[neighbor] += 1

    return tuple(ordering)


def _is_perfect_elimination_order(
    adjacency: tuple[frozenset[int], ...],
    ordering: tuple[int, ...],
) -> bool:
    position = {vertex: idx for idx, vertex in enumerate(ordering)}

    for vertex in ordering:
        later_neighbors = [
            neighbor for neighbor in adjacency[vertex] if position[neighbor] > position[vertex]
        ]
        for left, right in combinations(later_neighbors, 2):
            if right not in adjacency[left]:
                return False
    return True


def _maximal_cliques(cliques: list[tuple[int, ...]]) -> tuple[tuple[int, ...], ...]:
    unique = []
    seen: set[tuple[int, ...]] = set()
    for clique in cliques:
        if clique in seen:
            continue
        seen.add(clique)
        unique.append(clique)

    clique_sets = [set(clique) for clique in unique]
    maximal = []
    for idx, clique in enumerate(unique):
        clique_set = clique_sets[idx]
        if any(clique_set < other for other in clique_sets):
            continue
        maximal.append(clique)

    return tuple(sorted(maximal, key=lambda clique: (clique[0], len(clique), clique)))


def _edge(i: int, j: int) -> PatternEntry:
    if i <= j:
        return (i, j)
    return (j, i)

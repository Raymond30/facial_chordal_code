import pytest

from sdp_preprocess import (
    ChordalExtensionOptions,
    SymmetricSparsityPattern,
    compute_chordal_extension,
    is_chordal,
)


def test_path_graph_is_already_chordal():
    pattern = SymmetricSparsityPattern.from_edges(4, [(0, 1), (1, 2), (2, 3)])

    result = compute_chordal_extension(pattern, ChordalExtensionOptions(ordering="min_degree"))

    assert result.fill_edges == ()
    assert result.chordal_pattern == pattern
    assert result.maximal_cliques == ((0, 1), (1, 2), (2, 3))
    assert result.diagnostics.is_chordal is True
    assert result.diagnostics.clique_sizes == (2, 2, 2)


def test_four_cycle_gets_one_fill_edge_with_natural_ordering():
    pattern = SymmetricSparsityPattern.from_edges(4, [(0, 1), (1, 2), (2, 3), (0, 3)])

    result = compute_chordal_extension(pattern, ChordalExtensionOptions(ordering="natural"))

    assert result.fill_edges == ((1, 3),)
    assert result.chordal_pattern.contains(1, 3)
    assert result.maximal_cliques == ((0, 1, 3), (1, 2, 3))
    assert result.diagnostics.original_edge_count == 4
    assert result.diagnostics.chordal_edge_count == 5
    assert result.diagnostics.fill_edge_count == 1
    assert result.diagnostics.is_chordal is True


def test_chordality_checker_rejects_induced_four_cycle():
    pattern = SymmetricSparsityPattern.from_edges(4, [(0, 1), (1, 2), (2, 3), (0, 3)])

    assert not is_chordal(pattern)


def test_chordality_checker_accepts_tree_with_high_degree_center():
    pattern = SymmetricSparsityPattern.from_edges(4, [(0, 1), (0, 2), (0, 3)])

    assert is_chordal(pattern)


def test_chordal_extension_can_skip_verification():
    pattern = SymmetricSparsityPattern.from_edges(3, [(0, 1)])

    result = compute_chordal_extension(
        pattern,
        ChordalExtensionOptions(ordering="natural", verify_chordal=False),
    )

    assert result.diagnostics.is_chordal is None


def test_unsupported_ordering_raises():
    pattern = SymmetricSparsityPattern.from_edges(2, [(0, 1)])

    with pytest.raises(ValueError, match="Unsupported chordal ordering"):
        compute_chordal_extension(pattern, ChordalExtensionOptions(ordering="symamd"))  # type: ignore[arg-type]

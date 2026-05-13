import numpy as np
from scipy import sparse

from sdp_preprocess import SDPProblem, aggregate_sparsity_pattern, tiny_degenerate_sdp


def test_aggregate_sparsity_pattern_includes_all_diagonals():
    problem = tiny_degenerate_sdp()

    pattern = aggregate_sparsity_pattern(problem)

    assert pattern.n == 3
    assert pattern.diagonal_entries == ((0, 0), (1, 1), (2, 2))
    assert pattern.off_diagonal_edges == ()
    assert pattern.nnz_upper == 3


def test_aggregate_sparsity_pattern_treats_support_as_undirected():
    C = np.array(
        [
            [1.0, 2.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0],
        ]
    )
    A = [
        np.array(
            [
                [0.0, 0.0, 4.0],
                [0.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
            ]
        )
    ]
    problem = SDPProblem(C=C, A=A, b=[1.0])

    pattern = aggregate_sparsity_pattern(problem)

    assert pattern.upper_entries == ((0, 0), (0, 1), (0, 2), (1, 1), (2, 2))
    assert pattern.contains(1, 0)
    assert pattern.contains(2, 0)
    assert not pattern.contains(1, 2)


def test_aggregate_sparsity_pattern_ignores_explicit_sparse_zeros():
    C = sparse.coo_matrix(
        ([1.0, 0.0], ([0, 1], [0, 2])),
        shape=(3, 3),
    ).tocsr()
    problem = SDPProblem(C=C, A=[sparse.eye(3, format="csr")], b=[1.0])

    pattern = aggregate_sparsity_pattern(problem)

    assert not pattern.contains(1, 2)
    assert pattern.upper_entries == ((0, 0), (1, 1), (2, 2))


def test_sparsity_pattern_adjacency_matrix_is_symmetric():
    problem = SDPProblem(
        C=np.array([[1.0, 5.0], [5.0, 2.0]]),
        A=[],
        b=[],
    )
    pattern = aggregate_sparsity_pattern(problem)

    adjacency = pattern.to_adjacency_matrix()

    assert adjacency.toarray().tolist() == [[0, 1], [1, 0]]

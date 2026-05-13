import numpy as np
import pytest
from scipy import sparse

from sdp_preprocess import SDPProblem, tiny_degenerate_sdp, validate_problem


def test_tiny_degenerate_sdp_is_valid_and_sparse():
    problem = tiny_degenerate_sdp()

    result = validate_problem(problem)

    assert result.valid
    assert problem.n == 3
    assert problem.m == 2
    assert sparse.isspmatrix_csr(problem.C)
    assert all(sparse.isspmatrix_csr(matrix) for matrix in problem.A)
    assert problem.metadata["known_face_rank"] == 2


def test_constructor_rejects_constraint_count_mismatch():
    C = np.eye(2)
    A = [np.eye(2)]

    with pytest.raises(ValueError, match="len\\(A\\) == len\\(b\\)"):
        SDPProblem(C=C, A=A, b=[1.0, 2.0])


def test_constructor_rejects_matrix_shape_mismatch():
    C = np.eye(2)
    A = [np.eye(3)]

    with pytest.raises(ValueError, match="does not match C shape"):
        SDPProblem(C=C, A=A, b=[1.0])


def test_validation_reports_nonsymmetric_matrix():
    problem = SDPProblem(
        C=np.eye(2),
        A=[np.array([[1.0, 1.0], [0.0, 0.0]])],
        b=[1.0],
    )

    result = validate_problem(problem)

    assert not result.valid
    assert any(issue.field == "A[0]" and "symmetric" in issue.message for issue in result.issues)


def test_validation_reports_nonfinite_entries():
    problem = SDPProblem(
        C=np.array([[1.0, np.nan], [np.nan, 1.0]]),
        A=[np.eye(2)],
        b=[1.0],
    )

    result = validate_problem(problem)

    assert not result.valid
    assert any(issue.field == "C" and "finite" in issue.message for issue in result.issues)


def test_inner_product_counts_symmetric_off_diagonal_entries():
    A = np.array([[0.0, 2.0], [2.0, 0.0]])
    X = np.array([[0.0, 3.0], [3.0, 0.0]])

    assert SDPProblem.inner_product(A, X) == pytest.approx(12.0)


def test_constraint_values_match_problem_data():
    problem = tiny_degenerate_sdp()
    X = np.diag([0.25, 0.75, 0.0])

    values = problem.constraint_values(X)

    assert values.tolist() == pytest.approx([1.0, 0.0])

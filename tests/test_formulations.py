import numpy as np

from sdp_preprocess import (
    ChordalExtensionOptions,
    SDPProblem,
    ScalarVariable,
    build_chordal_only_formulation,
    build_combined_formulation,
    build_fr_only_formulation,
    build_original_formulation,
    tiny_degenerate_sdp,
)


def test_original_formulation_uses_upper_triangular_off_diagonal_coefficients():
    problem = SDPProblem(
        C=np.array([[0.0, 2.0], [2.0, 0.0]]),
        A=[np.array([[1.0, 3.0], [3.0, 4.0]])],
        b=[5.0],
    )

    formulation = build_original_formulation(problem)

    x01 = ScalarVariable("X", 0, 0, 1)
    assert formulation.mode == "original"
    assert formulation.diagnostics.scalar_variable_count == 3
    assert formulation.diagnostics.equality_constraint_count == 1
    assert formulation.diagnostics.psd_cone_sizes == (2,)
    assert formulation.objective.coefficient(x01) == 4.0
    assert formulation.equalities[0].expression.coefficient(x01) == 6.0
    assert formulation.equalities[0].rhs == 5.0


def test_scalar_variable_normalizes_reversed_entry_indices():
    assert ScalarVariable("X", 0, 2, 0) == ScalarVariable("X", 0, 0, 2)


def test_fr_only_formulation_uses_reduced_problem_data():
    problem = tiny_degenerate_sdp()
    V = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ]
    )

    formulation = build_fr_only_formulation(problem, V)

    r00 = ScalarVariable("R", 0, 0, 0)
    r11 = ScalarVariable("R", 0, 1, 1)
    assert formulation.mode == "fr_only"
    assert formulation.diagnostics.scalar_variable_count == 3
    assert formulation.diagnostics.equality_constraint_count == 2
    assert formulation.diagnostics.psd_cone_sizes == (2,)
    assert formulation.diagnostics.face_rank == 2
    assert formulation.objective.coefficient(r00) == 1.0
    assert formulation.objective.coefficient(r11) == 2.0
    assert formulation.reduced_problem is not None
    assert formulation.reduced_problem.n == 2


def test_chordal_only_formulation_uses_chordal_pattern_and_cliques():
    C = np.array(
        [
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
        ]
    )
    problem = SDPProblem(C=C, A=[], b=[])

    formulation = build_chordal_only_formulation(
        problem,
        chordal_options=ChordalExtensionOptions(ordering="natural"),
    )

    assert formulation.mode == "chordal_only"
    assert formulation.chordal_extension is not None
    assert formulation.chordal_extension.fill_edges == ((1, 3),)
    assert formulation.chordal_extension.maximal_cliques == ((0, 1, 3), (1, 2, 3))
    assert formulation.diagnostics.scalar_variable_count == 9
    assert formulation.diagnostics.equality_constraint_count == 0
    assert formulation.diagnostics.psd_cone_sizes == (3, 3)
    assert formulation.diagnostics.clique_sizes == (3, 3)


def test_combined_formulation_tracks_zero_rank_local_face():
    problem = tiny_degenerate_sdp()
    V = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ]
    )

    formulation = build_combined_formulation(problem, V)

    assert formulation.mode == "combined"
    assert formulation.diagnostics.face_rank == 2
    assert formulation.diagnostics.clique_sizes == (1, 1, 1)
    assert formulation.diagnostics.local_face_ranks == (1, 1, 0)
    assert formulation.diagnostics.psd_cone_sizes == (1, 1)
    assert formulation.diagnostics.scalar_variable_count == 5
    assert formulation.diagnostics.equality_constraint_count == 5

    zero_rank_constraint = next(
        equality for equality in formulation.equalities if equality.name == "local_face[2](2,2)"
    )
    assert zero_rank_constraint.expression.coefficient(ScalarVariable("X", 0, 2, 2)) == 1.0
    assert len(zero_rank_constraint.expression.terms) == 1


def test_combined_formulation_expands_local_face_entrywise():
    problem = SDPProblem(
        C=np.array([[0.0, 1.0], [1.0, 0.0]]),
        A=[],
        b=[],
    )

    formulation = build_combined_formulation(problem, np.eye(2))

    link = next(
        equality for equality in formulation.equalities if equality.name == "local_face[0](0,1)"
    )
    assert formulation.diagnostics.local_face_ranks == (2,)
    assert formulation.diagnostics.psd_cone_sizes == (2,)
    assert link.expression.coefficient(ScalarVariable("X", 0, 0, 1)) == 1.0
    assert link.expression.coefficient(ScalarVariable("R", 0, 0, 1)) == -1.0
    assert link.rhs == 0.0

import numpy as np
import pytest

from sdp_preprocess import (
    CvxpySolverOptions,
    solve_chordal_only_sdp,
    solve_combined_sdp,
    solve_fr_only_sdp,
    solve_original_sdp,
    tiny_degenerate_sdp,
)


def _solver_options() -> CvxpySolverOptions:
    return CvxpySolverOptions(
        solver="SCS",
        solver_kwargs={"eps": 1e-7, "max_iters": 20_000},
    )


def _known_face_basis() -> np.ndarray:
    return np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ]
    )


@pytest.mark.parametrize(
    "solve",
    [
        lambda problem, options: solve_original_sdp(problem, options),
        lambda problem, options: solve_fr_only_sdp(problem, _known_face_basis(), options),
        lambda problem, options: solve_chordal_only_sdp(problem, options),
        lambda problem, options: solve_combined_sdp(problem, _known_face_basis(), options),
    ],
)
def test_tiny_degenerate_sdp_solve_modes_match_known_objective(solve):
    result = solve(tiny_degenerate_sdp(), _solver_options())

    assert result.status in {"optimal", "optimal_inaccurate"}
    assert result.objective_value == pytest.approx(1.0, abs=1e-5)
    assert result.diagnostics.primal_feasibility_residual is not None
    assert result.diagnostics.primal_feasibility_residual < 1e-5
    assert result.diagnostics.psd_residual is not None
    assert result.diagnostics.psd_residual < 1e-5
    assert result.diagnostics.solve_time >= 0.0
    assert result.diagnostics.preprocessing_time >= 0.0
    assert result.recovered_X is not None


def test_original_solve_diagnostics_and_recovered_matrix():
    result = solve_original_sdp(tiny_degenerate_sdp(), _solver_options())

    assert result.diagnostics.scalar_variable_count == 6
    assert result.diagnostics.equality_constraint_count == 2
    assert result.diagnostics.psd_cone_sizes == (3,)
    assert result.recovered_X is not None
    assert result.recovered_X.shape == (3, 3)
    assert result.recovered_X[0, 0] == pytest.approx(1.0, abs=1e-5)
    assert result.recovered_X[2, 2] == pytest.approx(0.0, abs=1e-6)


def test_fr_only_solve_diagnostics_recover_original_space_matrix():
    result = solve_fr_only_sdp(tiny_degenerate_sdp(), _known_face_basis(), _solver_options())

    assert result.diagnostics.scalar_variable_count == 3
    assert result.diagnostics.psd_cone_sizes == (2,)
    assert result.diagnostics.face_rank == 2
    assert result.recovered_X is not None
    assert result.recovered_X.shape == (3, 3)
    assert result.recovered_X[2, 2] == pytest.approx(0.0, abs=1e-12)


def test_chordal_only_solve_reports_cliques_and_nan_outside_pattern():
    result = solve_chordal_only_sdp(tiny_degenerate_sdp(), _solver_options())

    assert result.diagnostics.scalar_variable_count == 3
    assert result.diagnostics.psd_cone_sizes == (1, 1, 1)
    assert result.diagnostics.clique_sizes == (1, 1, 1)
    assert result.recovered_X is not None
    assert np.isnan(result.recovered_X[0, 1])
    assert result.recovered_X[0, 0] == pytest.approx(1.0, abs=1e-5)


def test_combined_solve_reports_local_face_ranks():
    result = solve_combined_sdp(tiny_degenerate_sdp(), _known_face_basis(), _solver_options())

    assert result.diagnostics.scalar_variable_count == 5
    assert result.diagnostics.equality_constraint_count == 5
    assert result.diagnostics.psd_cone_sizes == (1, 1)
    assert result.diagnostics.face_rank == 2
    assert result.diagnostics.local_face_ranks == (1, 1, 0)
    assert result.recovered_X is not None
    assert result.recovered_X[2, 2] == pytest.approx(0.0, abs=1e-7)

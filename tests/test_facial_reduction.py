import numpy as np
import pytest

from sdp_preprocess import (
    DEFAULT_MATLAB_EXECUTABLE,
    FacialReductionOptions,
    MatlabFRLibError,
    MatlabFRLibOptions,
    apply_facial_reduction,
    build_matlab_batch_command,
    tiny_degenerate_sdp,
    validate_face_basis,
    validate_problem,
)


def test_identity_facial_reduction_is_noop():
    problem = tiny_degenerate_sdp()

    result = apply_facial_reduction(problem)

    assert result.face_rank == problem.n
    assert result.V.tolist() == np.eye(problem.n).tolist()
    assert result.reduced_problem.n == problem.n
    assert result.reduced_problem.m == problem.m
    assert result.reduced_problem.dense_C().tolist() == problem.dense_C().tolist()
    assert validate_problem(result.reduced_problem).valid


def test_given_face_basis_reduces_tiny_degenerate_problem():
    problem = tiny_degenerate_sdp()
    V = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ]
    )

    result = apply_facial_reduction(problem, FacialReductionOptions(mode="given", V=V))

    assert result.face_rank == 2
    assert result.reduced_problem.n == 2
    assert result.reduced_problem.m == 2
    assert result.reduced_problem.dense_C().tolist() == [[1.0, 0.0], [0.0, 2.0]]
    assert result.reduced_problem.dense_A()[0].tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert result.reduced_problem.dense_A()[1].tolist() == [[0.0, 0.0], [0.0, 0.0]]
    assert result.reduced_problem.b.tolist() == [1.0, 0.0]
    assert result.reduced_problem.metadata["face_rank"] == 2
    assert validate_problem(result.reduced_problem).valid


def test_given_mode_requires_basis():
    with pytest.raises(ValueError, match="required"):
        apply_facial_reduction(
            tiny_degenerate_sdp(),
            FacialReductionOptions(mode="given"),
        )


def test_validate_face_basis_rejects_rank_deficient_basis():
    V = np.array(
        [
            [1.0, 2.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
    )

    with pytest.raises(ValueError, match="full column rank"):
        validate_face_basis(V, n=3)


def test_matlab_frlib_mode_requires_driver_script(tmp_path):
    executable = tmp_path / "matlab"
    executable.write_text("", encoding="utf-8")
    executable.chmod(0o755)
    options = MatlabFRLibOptions(executable=executable)

    with pytest.raises(MatlabFRLibError, match="driver_script"):
        apply_facial_reduction(
            tiny_degenerate_sdp(),
            FacialReductionOptions(mode="matlab_frlib", matlab_options=options),
        )


def test_matlab_command_uses_executable_and_driver_function(tmp_path):
    driver = tmp_path / "frlib_driver.m"
    driver.write_text("function frlib_driver(input_file, output_file)\nend\n", encoding="utf-8")
    options = MatlabFRLibOptions(
        executable=DEFAULT_MATLAB_EXECUTABLE,
        frlib_path=tmp_path / "frlib",
        driver_script=driver,
    )

    command = build_matlab_batch_command(
        options,
        input_file=tmp_path / "input.mat",
        output_file=tmp_path / "output.mat",
    )

    assert command[0] == str(DEFAULT_MATLAB_EXECUTABLE)
    assert command[1] == "-batch"
    assert "addpath" in command[2]
    assert "frlib_driver(" in command[2]
    assert "input.mat" in command[2]
    assert "output.mat" in command[2]

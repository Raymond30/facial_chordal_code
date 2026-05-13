"""Optional MATLAB/FRlib bridge for facial reduction.

This module intentionally keeps MATLAB out of the default Python path. It is a
process boundary around a user-supplied MATLAB driver function. The driver is
expected to read an input ``.mat`` file and write an output ``.mat`` file with
at least a matrix named ``V``.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.io import loadmat, savemat

from sdp_preprocess.problem import SDPProblem

DEFAULT_MATLAB_EXECUTABLE = Path("/Applications/MATLAB_R2024b.app/bin/matlab")


@dataclass(frozen=True)
class MatlabFRLibOptions:
    """Options for the optional MATLAB/FRlib bridge."""

    executable: str | Path = DEFAULT_MATLAB_EXECUTABLE
    frlib_path: str | Path | None = None
    driver_script: str | Path | None = None
    workdir: str | Path | None = None
    timeout_seconds: float | None = 300.0


@dataclass(frozen=True)
class MatlabFRLibResult:
    """Raw MATLAB/FRlib result before Python-side validation."""

    V: np.ndarray
    exposing_vectors: tuple[np.ndarray, ...]
    status: str
    message: str


class MatlabFRLibError(RuntimeError):
    """Raised when the optional MATLAB/FRlib bridge fails."""


def run_matlab_frlib(problem: SDPProblem, options: MatlabFRLibOptions) -> MatlabFRLibResult:
    """Run a user-supplied MATLAB FRlib driver and load its face basis."""
    executable = Path(options.executable)
    if not executable.exists():
        raise MatlabFRLibError(f"MATLAB executable does not exist: {executable}")
    if not executable.is_file():
        raise MatlabFRLibError(f"MATLAB executable is not a file: {executable}")
    if not os.access(executable, os.X_OK):
        raise MatlabFRLibError(f"MATLAB executable is not executable: {executable}")
    if options.driver_script is None:
        raise MatlabFRLibError(
            "matlab_frlib mode requires MatlabFRLibOptions.driver_script. "
            "The driver must read input_file and write output_file MAT files."
        )

    driver_script = Path(options.driver_script)
    if not driver_script.exists():
        raise MatlabFRLibError(f"MATLAB FRlib driver script does not exist: {driver_script}")

    if options.workdir is None:
        with tempfile.TemporaryDirectory(prefix="sdp_preprocess_frlib_") as tmpdir:
            return _run_in_directory(problem, options, Path(tmpdir))
    workdir = Path(options.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    return _run_in_directory(problem, options, workdir)


def build_matlab_batch_command(
    options: MatlabFRLibOptions,
    *,
    input_file: str | Path,
    output_file: str | Path,
) -> list[str]:
    """Build the ``matlab -batch`` command for an FRlib driver function."""
    if options.driver_script is None:
        raise MatlabFRLibError("driver_script is required to build the MATLAB command.")

    driver_script = Path(options.driver_script).resolve()
    statements = [f"addpath('{_matlab_quote(driver_script.parent)}')"]
    if options.frlib_path is not None:
        frlib_path = Path(options.frlib_path).resolve()
        statements.append(f"addpath('{_matlab_quote(frlib_path)}')")
        statements.append(f"run('{_matlab_quote(frlib_path / 'setup.m')}')")
    statements.append(
        f"{driver_script.stem}("
        f"'{_matlab_quote(Path(input_file))}', "
        f"'{_matlab_quote(Path(output_file))}'"
        ")"
    )
    return [str(options.executable), "-batch", "; ".join(statements)]


def _run_in_directory(
    problem: SDPProblem,
    options: MatlabFRLibOptions,
    directory: Path,
) -> MatlabFRLibResult:
    input_file = directory / "frlib_input.mat"
    output_file = directory / "frlib_output.mat"
    _write_problem_mat(problem, input_file)

    command = build_matlab_batch_command(options, input_file=input_file, output_file=output_file)
    completed = subprocess.run(
        command,
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=options.timeout_seconds,
        check=False,
    )
    if completed.returncode != 0:
        raise MatlabFRLibError(
            "MATLAB/FRlib driver failed with exit code "
            f"{completed.returncode}.\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
    if not output_file.exists():
        raise MatlabFRLibError(f"MATLAB/FRlib driver did not create output file: {output_file}")

    return _load_result_mat(output_file)


def _write_problem_mat(problem: SDPProblem, path: Path) -> None:
    A_stack = (
        np.stack([matrix.toarray() for matrix in problem.A], axis=2)
        if problem.m
        else np.zeros((problem.n, problem.n, 0))
    )
    savemat(
        path,
        {
            "C": problem.C.toarray(),
            "A": A_stack,
            "b": problem.b.reshape((-1, 1)),
            "name": problem.name,
        },
    )


def _load_result_mat(path: Path) -> MatlabFRLibResult:
    data = loadmat(path, squeeze_me=True)
    if "V" not in data:
        raise MatlabFRLibError("MATLAB/FRlib output must contain a matrix named V.")

    V = np.asarray(data["V"], dtype=float)
    if V.ndim == 1:
        V = V.reshape((-1, 1))

    return MatlabFRLibResult(
        V=V,
        exposing_vectors=_load_exposing_vectors(data),
        status=_load_optional_string(data, "status", default="success"),
        message=_load_optional_string(data, "message", default="MATLAB/FRlib completed."),
    )


def _load_exposing_vectors(data: dict[str, object]) -> tuple[np.ndarray, ...]:
    raw = data.get("exposing_vectors")
    if raw is None:
        return ()

    array = np.asarray(raw)
    if array.ndim == 2:
        return (np.asarray(array, dtype=float),)
    if array.ndim == 3:
        return tuple(np.asarray(array[:, :, idx], dtype=float) for idx in range(array.shape[2]))
    if array.dtype == object:
        return tuple(np.asarray(item, dtype=float) for item in array.flat)
    return ()


def _load_optional_string(data: dict[str, object], key: str, *, default: str) -> str:
    value = data.get(key)
    if value is None:
        return default
    array = np.asarray(value)
    if array.shape == ():
        return str(array.item())
    return str(array)


def _matlab_quote(path: Path) -> str:
    return str(path).replace("'", "''")

import os
from pathlib import Path

import numpy as np
import pytest

from sdp_preprocess import (
    DEFAULT_MATLAB_EXECUTABLE,
    FacialReductionOptions,
    MatlabFRLibOptions,
    apply_facial_reduction,
    tiny_degenerate_sdp,
    validate_problem,
)


pytestmark = pytest.mark.skipif(
    os.environ.get("SDP_PREPROCESS_RUN_FRLIB_TESTS") != "1",
    reason="FRlib integration tests are opt-in.",
)


def test_real_frlib_reduces_tiny_degenerate_sdp(tmp_path):
    frlib_path = Path(os.environ.get("SDP_PREPROCESS_FRLIB_PATH", ".external/frlib"))
    if not DEFAULT_MATLAB_EXECUTABLE.exists():
        pytest.skip(f"MATLAB executable not found: {DEFAULT_MATLAB_EXECUTABLE}")
    if not (frlib_path / "setup.m").exists():
        pytest.skip(f"FRlib setup.m not found: {frlib_path / 'setup.m'}")

    driver = tmp_path / "sdp_preprocess_real_frlib_driver.m"
    driver.write_text(
        "\n".join(
            [
                "function sdp_preprocess_real_frlib_driver(input_file, output_file)",
                "data = load(input_file);",
                "C = data.C;",
                "Astack = data.A;",
                "b = data.b(:);",
                "n = size(C, 1);",
                "m = size(Astack, 3);",
                "A = sparse(m, n*n);",
                "for k = 1:m",
                "    Ak = Astack(:, :, k);",
                "    A(k, :) = Ak(:)';",
                "end",
                "K.s = n;",
                "prg = frlibPrg(A, b, C(:), K);",
                "opts.useQR = 1;",
                "opts.quiet = 1;",
                "opts.maxIter = 5;",
                "red = prg.ReducePrimal('d', opts);",
                "if red.faces{end}.isProper",
                "    V = full(red.faces{end}.U{1});",
                "else",
                "    V = eye(n);",
                "end",
                "status = 'success';",
                "message = sprintf('FRlib reduced PSD block from %d to %d', n, red.K.s(1));",
                "reduced_K_s = red.K.s;",
                "original_K_s = prg.K.s;",
                "verify_red_cert = red.VerifyRedCert();",
                "save(output_file, 'V', 'status', 'message', 'reduced_K_s', 'original_K_s', 'verify_red_cert');",
                "end",
            ]
        ),
        encoding="utf-8",
    )

    problem = tiny_degenerate_sdp()
    result = apply_facial_reduction(
        problem,
        FacialReductionOptions(
            mode="matlab_frlib",
            matlab_options=MatlabFRLibOptions(
                executable=DEFAULT_MATLAB_EXECUTABLE,
                frlib_path=frlib_path,
                driver_script=driver,
                workdir=tmp_path / "matlab_work",
                timeout_seconds=180.0,
            ),
        ),
    )

    assert result.diagnostics.status == "success"
    assert "FRlib reduced PSD block from 3 to 2" in result.diagnostics.message
    assert result.face_rank == 2
    assert result.V.shape == (3, 2)
    assert np.allclose(result.V.T @ result.V, np.eye(2))
    assert result.reduced_problem.n == 2
    assert result.reduced_problem.dense_C().tolist() == [[1.0, 0.0], [0.0, 2.0]]
    assert result.reduced_problem.dense_A()[1].tolist() == [[0.0, 0.0], [0.0, 0.0]]
    assert validate_problem(result.reduced_problem).valid

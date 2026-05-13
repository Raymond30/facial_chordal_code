import os

import numpy as np
import pytest

from sdp_preprocess import (
    DEFAULT_MATLAB_EXECUTABLE,
    FacialReductionOptions,
    MatlabFRLibOptions,
    apply_facial_reduction,
    tiny_degenerate_sdp,
)


pytestmark = pytest.mark.skipif(
    os.environ.get("SDP_PREPROCESS_RUN_MATLAB_TESTS") != "1",
    reason="MATLAB integration tests are opt-in.",
)


def test_matlab_frlib_smoke_identity_driver(tmp_path):
    if not DEFAULT_MATLAB_EXECUTABLE.exists():
        pytest.skip(f"MATLAB executable not found: {DEFAULT_MATLAB_EXECUTABLE}")

    driver = tmp_path / "sdp_preprocess_identity_driver.m"
    driver.write_text(
        "\n".join(
            [
                "function sdp_preprocess_identity_driver(input_file, output_file)",
                "data = load(input_file);",
                "n = size(data.C, 1);",
                "V = eye(n);",
                "status = 'success';",
                "message = 'identity smoke test completed';",
                "save(output_file, 'V', 'status', 'message');",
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
                driver_script=driver,
                workdir=tmp_path / "matlab_work",
                timeout_seconds=120.0,
            ),
        ),
    )

    assert result.diagnostics.status == "success"
    assert result.diagnostics.message == "identity smoke test completed"
    assert result.face_rank == problem.n
    assert np.allclose(result.V, np.eye(problem.n))
    assert result.reduced_problem.dense_C().tolist() == problem.dense_C().tolist()

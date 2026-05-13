"""Small SDP instances used by examples and tests."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from sdp_preprocess.problem import SDPProblem


def tiny_degenerate_sdp() -> SDPProblem:
    """Return a tiny sparse degenerate SDP with a known exposed face.

    The constraint ``X[2, 2] = 0`` forces the final row and column of any PSD
    feasible ``X`` to be zero. This is intentionally small and is meant for
    validation and later facial-reduction tests, not solver benchmarking.
    """
    C = sparse.csr_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        )
    )
    A_trace = sparse.eye(3, format="csr")
    A_degenerate = sparse.csr_matrix(([1.0], ([2], [2])), shape=(3, 3))
    b = np.array([1.0, 0.0])

    return SDPProblem(
        C=C,
        A=(A_trace, A_degenerate),
        b=b,
        name="tiny_degenerate_sdp",
        metadata={
            "known_face_rank": 2,
            "degenerate_constraint": "X[2, 2] = 0",
        },
    )

"""Print the tiny sparse degenerate SDP used by early tests."""

from __future__ import annotations

from sdp_preprocess import tiny_degenerate_sdp, validate_problem


def main() -> None:
    problem = tiny_degenerate_sdp()
    validation = validate_problem(problem)
    validation.raise_for_errors()

    print(f"name: {problem.name}")
    print(f"n: {problem.n}")
    print(f"m: {problem.m}")
    print(f"b: {problem.b.tolist()}")
    print(f"known_face_rank: {problem.metadata['known_face_rank']}")


if __name__ == "__main__":
    main()

# SDP Preprocessing Implementation Plan

This plan tracks implementation progress for the Python-first SDP preprocessing
pipeline. MATLAB/FRlib integration is explicitly out of scope for Milestone 1.

## Repository Inspection

Initial repository contents:

- `AGENTS.md`
- `plans/PLANS.md`

No Python package, tests, examples, or project metadata existed before
Milestone 1.

## Planned File Changes

Milestone 1 adds:

- `pyproject.toml`: package metadata, runtime dependencies, pytest config.
- `src/sdp_preprocess/__init__.py`: public package exports.
- `src/sdp_preprocess/problem.py`: SDP problem data structure and matrix
  normalization helpers.
- `src/sdp_preprocess/validation.py`: validation checks and result objects.
- `src/sdp_preprocess/examples.py`: reusable tiny SDP constructors.
- `examples/small_degenerate_sparse_sdp.py`: runnable example script.
- `tests/test_problem_validation.py`: pytest coverage for data structure and
  validation behavior.

## Design Decisions

- Use Python as the primary implementation language.
- Represent SDP data for problems of the form
  `min <C, X>` subject to `<A_i, X> = b_i`, `X in S_+^n`.
- Store `C` and `A_i` internally as scipy CSR sparse matrices so sparse inputs
  remain sparse and dense inputs have a consistent internal representation.
- Validate dimensions, finite numeric values, and symmetry with a configurable
  tolerance.
- Keep symmetric inner products centralized in `SDPProblem.inner_product` so
  later upper-triangular vectorizations can preserve the off-diagonal factor of
  two correctly.
- Provide a tiny sparse degenerate SDP where the constraint `X[2, 2] = 0`
  forces the last row and column to vanish for PSD feasible points.

## Milestones

### Milestone 1: Data Structures, Validation, Tiny Example

Status: complete

Tasks:

- [x] Inspect repository structure.
- [x] Propose files to add or modify.
- [x] Create Python package skeleton.
- [x] Implement SDP problem data structure.
- [x] Implement validation utilities.
- [x] Add a tiny sparse degenerate SDP example.
- [x] Add pytest tests for data structure and validation.
- [x] Run pytest and record results.

Verification:

- `pytest -q`: 7 passed.
- `python examples/small_degenerate_sparse_sdp.py`: printed the expected
  `tiny_degenerate_sdp` metadata with `n = 3`, `m = 2`, and known face rank 2.

### Milestone 2: Sparsity Graph and Chordal Extension

Status: not started

### Milestone 3: Facial Reduction Wrapper

Status: not started

### Milestone 4: Formulations

Status: not started

### Milestone 5: Solver Wrappers and Diagnostics

Status: not started

### Milestone 6: Equivalence and Residual Tests

Status: not started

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

Status: complete

Planned additions:

- `src/sdp_preprocess/sparsity.py`: aggregate symmetric sparsity pattern
  construction from `C` and all `A_i`.
- `src/sdp_preprocess/chordal.py`: heuristic chordal extension, fill edge
  reporting, maximal clique extraction, and chordality verification.
- `tests/test_sparsity_graph.py`: aggregate sparsity pattern tests.
- `tests/test_chordal_extension.py`: chordal extension and clique tests.

Design decisions:

- Represent symmetric sparsity patterns by upper-triangular entries `(i, j)`
  with `i <= j`; all diagonal entries are always included in aggregate SDP
  patterns.
- Treat off-diagonal support as undirected: a nonzero at either `(i, j)` or
  `(j, i)` contributes the edge `{i, j}`.
- Implement a practical min-degree elimination heuristic in pure Python for
  the first chordal extension. This is a fill-reducing heuristic, not a
  globally minimum-fill guarantee.
- Support `ordering = "natural"` and `ordering = "min_degree"` initially.
  Reserve `"symamd"` as a future option rather than silently overclaiming AMD
  behavior.
 
Tasks:

- [x] Update this plan before code changes.
- [x] Implement aggregate sparsity pattern utilities.
- [x] Implement chordal extension and clique extraction.
- [x] Export Milestone 2 public APIs.
- [x] Add pytest coverage.
- [x] Run pytest and record results.

Verification:

- `pytest -q`: 17 passed.

### Milestone 3: Facial Reduction Wrapper

Status: complete

Planned additions:

- `src/sdp_preprocess/facial_reduction.py`: public facial-reduction interface,
  identity mode, given-basis mode, reduced SDP construction, diagnostics.
- `src/sdp_preprocess/matlab_frlib.py`: optional MATLAB/FRlib hook with the
  MATLAB executable path supplied as `/Applications/MATLAB_R2024b.app/bin/matlab`.
- `tests/test_facial_reduction.py`: tests for identity mode, given-basis mode,
  validation errors, and MATLAB wrapper command construction without requiring
  FRlib or MATLAB execution in normal tests.

Design decisions:

- Keep MATLAB optional. Basic imports and tests must work without running
  MATLAB or having FRlib on the MATLAB path.
- Support three modes at the public interface:
  `identity`, `given`, and `matlab_frlib`.
- In `identity` mode, return `V = I` and reduced data equal to the original
  problem.
- In `given` mode, validate that `V` is an `n`-row, full-column-rank basis,
  then build reduced data as `C_fr = V.T @ C @ V`,
  `A_fr_i = V.T @ A_i @ V`, with `b` unchanged.
- In `matlab_frlib` mode, delegate to an optional wrapper that can later be
  connected to an actual FRlib script/protocol. For now it fails clearly if no
  FRlib MATLAB driver script is supplied.

Tasks:

- [x] Update this plan before code changes.
- [x] Implement facial reduction data classes and pure-Python modes.
- [x] Implement optional MATLAB/FRlib hook boundary.
- [x] Export Milestone 3 public APIs.
- [x] Add pytest coverage.
- [x] Run pytest and record results.

Verification:

- Confirmed `/Applications/MATLAB_R2024b.app/bin/matlab` exists and is executable.
- `.venv/bin/python -m pytest -q`: 23 passed.
- Real MATLAB smoke test for generic wrapper:
  `SDP_PREPROCESS_RUN_MATLAB_TESTS=1 .venv/bin/python -m pytest tests/test_matlab_frlib_integration.py -q -s`:
  1 passed.
- Real FRlib integration test:
  `SDP_PREPROCESS_RUN_FRLIB_TESTS=1 SDP_PREPROCESS_FRLIB_PATH=.external/frlib .venv/bin/python -m pytest tests/test_frlib_real_integration.py -q -s`:
  1 passed. FRlib reduced the tiny degenerate SDP PSD block from 3 to 2 and
  returned a valid 3-by-2 face basis.

Compatibility note:

- The upstream `frankpermenter/frlib` checkout uses the old MATLAB
  `linprog(..., x0, options)` signature. MATLAB R2024b rejects that call.
  The local ignored checkout at `.external/frlib` was patched to call
  `linprog(c, Aineq, bineq, Aeq, beq, lbnd, ubnd, options)`.

### Milestone 4: Formulations

Status: complete

Planned additions:

- `src/sdp_preprocess/formulations.py`: solver-neutral formulation objects
  for original, FR-only, chordal-only, and combined FR + chordal forms.
- `tests/test_formulations.py`: structural tests for variable maps,
  off-diagonal coefficients, PSD cone sizes, clique sizes, local face ranks,
  and linking constraints.

Design decisions:

- Keep Milestone 4 solver-neutral. The formulation layer records scalar
  variables, objective coefficients, equality constraints, PSD block metadata,
  and diagnostics, but does not call CVXPY or any solver yet.
- Represent symmetric matrix variables by upper-triangular scalar variables.
  Coefficients for `<A, X>` use `A_ij + A_ji` on off-diagonal entries, matching
  the required factor of two for symmetric data.
- Original and FR-only formulations use dense symmetric variable blocks and a
  single PSD block.
- Chordal-only uses a shared sparse global `X` variable on the chordal pattern
  and PSD constraints on maximal clique submatrices.
- Combined FR + chordal uses a shared sparse global `X` variable plus one local
  PSD variable `R_l` per clique-local face rank. It expands
  `X[beta_l,beta_l] = V_l R_l V_l.T` entrywise using upper-triangular variables.

Tasks:

- [x] Update this plan before code changes.
- [x] Implement solver-neutral formulation data structures.
- [x] Implement original and FR-only formulations.
- [x] Implement chordal-only formulation.
- [x] Implement combined FR + chordal formulation with local face bases.
- [x] Export Milestone 4 public APIs.
- [x] Add pytest coverage.
- [x] Run pytest and record results.

Verification:

- `.venv/bin/python -m pytest -q`: 29 passed, 2 skipped.

### Milestone 5: Solver Wrappers and Diagnostics

Status: complete

Planned additions:

- `src/sdp_preprocess/diagnostics.py`: solve diagnostics data structure,
  equality residual helpers, PSD residual helpers, and recovered-X utilities.
- `src/sdp_preprocess/solvers.py`: CVXPY solver wrapper for solver-neutral
  formulations and convenience solve functions for original, FR-only,
  chordal-only, and combined formulations.
- `tests/test_solvers_diagnostics.py`: solve the tiny degenerate SDP through
  each formulation and check objective, residuals, PSD diagnostics, and
  structural counts.

Design decisions:

- Use CVXPY for the first correctness-oriented Python modeling prototype.
- Keep solver-specific logic behind wrappers so SCS, Clarabel, MOSEK, or later
  direct exporters can be swapped.
- Default to Clarabel when available, otherwise SCS. Tests use SCS explicitly
  for predictable open-source availability.
- Build CVXPY variables from the solver-neutral upper-triangular scalar
  formulation introduced in Milestone 4.
- Report objective value, equality residual, PSD residual/min eigenvalue,
  scalar variable count, equality count, PSD cone sizes, clique sizes, face
  rank, local face ranks, preprocessing time, solve time, solver name, and
  status.
- For sparse/chordal formulations, recovered dense `X` leaves entries outside
  the represented pattern as `NaN`; diagnostics are computed from formulation
  equalities and PSD blocks rather than assuming a unique dense completion.

Tasks:

- [x] Update this plan before code changes.
- [x] Add CVXPY dependency.
- [x] Implement diagnostic data structures and residual helpers.
- [x] Implement CVXPY formulation wrapper.
- [x] Implement solve convenience functions for all four modes.
- [x] Export Milestone 5 public APIs.
- [x] Add pytest coverage.
- [x] Run pytest and record results.

Verification:

- `.venv/bin/python -m pytest tests/test_solvers_diagnostics.py -q`: 8 passed.
- `.venv/bin/python -m pytest -q`: 37 passed, 2 skipped.

### Milestone 6: Equivalence and Residual Tests

Status: not started

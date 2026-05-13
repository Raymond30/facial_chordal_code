# AGENTS.md

## Project context

This repository implements preprocessing methods for sparse and degenerate semidefinite programs.

The main method combines facial reduction and chordal decomposition for SDPs of the form

    min_X <C, X>
    s.t.  <A_i, X> = b_i, i = 1,...,m
          X in S_+^n.

## Implementation language

Use Python as the main implementation language.

MATLAB may be used only through an optional wrapper for FRlib facial reduction. The main pipeline should not depend on MATLAB unless explicitly requested.

When MATLAB is explicitly needed, use:

    /Applications/MATLAB_R2024b.app/bin/matlab

FRlib integration should remain optional and isolated behind the MATLAB wrapper.

## Python stack

Prefer:
- numpy and scipy for linear algebra and sparse matrices
- networkx or scipy sparse graph utilities for sparsity graphs
- cvxpy for the first correctness-oriented modeling prototype
- pytest for tests

Keep solver-specific code behind wrappers so that CVXPY/SCS/MOSEK/Clarabel or future ADMM implementations can be swapped later.

## Implementation rules

- Keep the code modular.
- Do not assume the chordal extension is globally minimum fill; use practical heuristics and document them.
- Be careful with symmetric inner products: off-diagonal entries contribute a factor of 2 when using upper-triangular variables.
- Include diagnostics for objective value, feasibility residuals, PSD residuals, cone sizes, clique sizes, preprocessing time, and solve time.
- For large changes, first update a plan file under `plans/`.

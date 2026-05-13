You are helping me implement a preprocessing technique for solving sparse and degenerate semidefinite programs from scratch.

Mathematical goal
=================

We start from a primal SDP

    min_X      <C, X>
    s.t.       <A_i, X> = b_i,  i = 1,...,m
               X in S_+^n.

The algorithm combines facial reduction and chordal decomposition.

Step 1: Facial reduction
------------------------

Use facial reduction to identify the minimal or at least a smaller face of the feasible PSD cone. The face should be represented as

    X = V R V^T,

where V is n-by-r with full column rank and R in S_+^r.

If MATLAB FRlib is available, use it through a clean wrapper. Otherwise, design the code so that a placeholder/no-op facial reduction can be used for testing.

The FR wrapper should return:

    V
    face_rank r
    exposing_vectors, if available
    diagnostics/status
    reduced SDP data for the FR-only baseline:
        C_fr = V^T C V
        A_fr_i = V^T A_i V
        b

Step 2: Chordal extension
-------------------------

Construct the aggregate sparsity graph from the supports of C and all A_i. Include all diagonal entries.

Then compute a chordal extension and extract maximal cliques

    beta_1, ..., beta_p.

Important: exact minimum-fill chordal completion is hard, so implement a practical heuristic first, e.g. AMD/symamd/min-degree ordering. Be explicit in the code comments that this is a heuristic chordal extension, not necessarily globally minimum fill.

The chordal module should return:

    original sparsity graph
    chordal sparsity graph
    fill edges
    maximal cliques beta_l
    diagnostics such as clique sizes and number of fill edges

Step 3: Proposed combined reformulation
---------------------------------------

Given V and cliques beta_l, define

    W_l = P_{beta_l} V,

where P_{beta_l} selects the rows indexed by beta_l.

For each clique, compute a full-column-rank basis V_l for range(W_l). Use a numerically stable rank-revealing QR or SVD with a tolerance. Let

    d_l = rank(W_l),

and V_l be |beta_l|-by-d_l.

Then formulate the equivalent sparse SDP:

    min_{X, R_1,...,R_p}    <C, X>
    s.t.                   <A_i, X> = b_i,  i=1,...,m
                           X[beta_l, beta_l] = V_l R_l V_l^T,  l=1,...,p
                           R_l in S_+^{d_l},  l=1,...,p.

Here X should only contain variables on the chordal sparsity pattern, not a dense n-by-n matrix. Use a unique symmetric-entry indexing map for entries (j,k) with j <= k in the chordal pattern.

The equality

    X[beta_l, beta_l] = V_l R_l V_l^T

should be expanded entrywise over each clique. Since the same X entry may appear in multiple cliques, using a shared global sparse X variable automatically enforces consistency.

Implementation target
=====================

Implement this primarily in Python.

Use MATLAB only as an optional bridge for FRlib facial reduction if needed. The rest of the pipeline should be pure Python.

Suggested file structure:

    /src/sdp_preprocess
        __init__.py
        problem.py
        validation.py
        sparsity.py
        chordal.py
        facial_reduction.py
        matlab_frlib.py
        local_faces.py
        formulations.py
        solvers.py
        diagnostics.py
        recovery.py

    /examples
        small_degenerate_sparse_sdp.py
        sensor_network_like_sdp.py

    /tests
        test_problem_validation.py
        test_sparsity_graph.py
        test_chordal_extension.py
        test_local_face_basis.py
        test_formulations.py
        test_equivalence_small_examples.py

For the first implementation, use CVXPY as the modeling layer for correctness. Structure the code so that later we can replace CVXPY by a direct conic-form exporter or by a custom ADMM solver.

The facial reduction module should support three modes:

    mode = "identity":
        no-op facial reduction, V = I. Useful for testing chordal-only behavior.

    mode = "given":
        user directly provides V.

    mode = "matlab_frlib":
        Python calls MATLAB/FRlib through a wrapper and receives V.

Do not make MATLAB a required dependency for basic tests.

Baselines
=========

Implement three solve modes:

1. Original SDP:
       solve the dense original problem.

2. Facial-reduction-only SDP:
       X = V R V^T, solve over R in S_+^r.

3. Chordal-only SDP:
       use chordal decomposition on X without facial reduction.

4. Proposed combined method:
       use both facial reduction and chordal decomposition:
       X[beta_l,beta_l] = V_l R_l V_l^T, R_l PSD.

Return comparable diagnostics for all modes:

    primal objective
    primal feasibility residual
    PSD/min-eigenvalue diagnostics
    solve time
    preprocessing time
    number of scalar variables
    PSD cone sizes
    number of equality constraints
    clique sizes
    face rank r
    local face ranks d_l

Important implementation details
================================

1. Symmetric inner products:
   Be careful with off-diagonal factors. If using a vector of upper-triangular entries, then

       <A, X> = sum_i A_ii X_ii + 2 sum_{i<j} A_ij X_ij

   for symmetric A and X.

2. Sparsity graph:
   The aggregate graph should include any off-diagonal entry appearing in C or any A_i. Also include all diagonals.

3. Local basis V_l:
   For each clique beta_l:
       W_l = V(beta_l, :)
       compute numerical rank d_l
       compute V_l as an orthonormal basis for range(W_l)
   Use tolerance such as:
       tol = opts.rank_tol * max(size(W_l)) * norm(W_l, 2)
   with a sensible default.

4. Chordal completion:
   Implement a practical heuristic first. Do not overclaim that the extension is globally minimal. Include options:
       opts.ordering = "symamd" | "natural" | "min_degree"
       opts.verify_chordal = true

5. Solver interface:
   Start with YALMIP + SeDuMi for correctness.
   Add a wrapper:
       result = solve_with_yalmip_sedumi(model, opts)
   so the solver can later be replaced by direct SeDuMi or ADMM.

6. Recovery:
   From the proposed formulation, recover sparse/dense X for diagnostics.
   For dense recovery, fill entries on the chordal pattern from the global X variables. For entries outside the chordal pattern, leave NaN or zero depending on the diagnostic. Do not falsely claim a unique dense completion unless it is explicitly computed.

7. Testing:
   Create small synthetic SDPs where the face is known. For example:
       X_33 = 0 implies row/column 3 must vanish for PSD X.
   Then verify that facial reduction detects a smaller face, and that the combined formulation gives the same objective as the original SDP.

Deliverables
============

Please implement this incrementally.

Milestone 1:
    Create the data structures, validation code, and a tiny example SDP.

Milestone 2:
    Implement aggregate sparsity graph, chordal extension, and clique extraction.

Milestone 3:
    Implement the facial reduction wrapper with a no-op fallback and FRlib hook.

Milestone 4:
    Implement the three formulations:
        original
        FR-only
        chordal-only
        combined FR + chordal

Milestone 5:
    Add CVXPY + Clarabel solve wrappers and diagnostics.

Milestone 6:
    Add tests comparing objective values and feasibility residuals on small examples.

Before writing large amounts of code, inspect the current repository structure and tell me what files you plan to add or modify. Then proceed milestone by milestone.
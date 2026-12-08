# fidelity3 progress log (branch fidelity3 from main b29eb13)

Standard (Jacob): no difference is accepted as noise without the first divergence found by a call-by-call trace from identical inputs,
then either a fix or a replay proof naming the diverging operation; no tolerance relaxed.
Scratch: /tmp/fid3 (Octave: a copy of Dynare 7.2's matlab tree in /tmp/fid3/dyn/matlab with traced routines, the rest symlinked;
/tmp/fid3/octrun.sh <dir> <mod> runs a file there with `PF_TRACE` set; /tmp/fid3/cmptrace.py compares two traces line by line;
Octave 8.4's sources of the sparse solvers in /tmp/fid3/octsrc, fetched from the gnu-octave GitHub mirror, tag release-8-4-0).
Acceptance (single files): /tmp/fid3/acc.sh <ids> (Octave mode, Octave draws `JDYN_ACCEPT_RNG=octave`, bugs reproduced, as the sweep).

New debugging hook: `JDynCore._PF_TRACE[]` (src/steady.jl) receives one line of text at the points where the traced Octave copy writes
its trace: `DS in/start/out` (dynare_solve), `TRcall`/`TR` (trust_region.m iterations), `SS1`/`SS2` (terminal steady states of
create_scenario), `HOM` (homotopy iterations), `N`/`L` (sim1's Newton iterations and linear solves), `INFO` (pfwee periods). Values
are hex, as Octave's num2hex.

## Item 1: pfwee_homotopy_marginal_linearization, pfwee_homotopy_marglin_condpaths (and the condpaths class) -- DONE
First divergences, in the order the trace found them (each fixed, then the trace rerun):
1. The initial `steady`: dynare_solve randomises the zero initial guess (rand*10) and trust_region.m stops at tolf; the result was
   identical to Octave's (`DS out` 400029f800028e97,...), but JDyn then *polished* the root to machine precision (a JDyn addition,
   5e-8 relative here). Fix (both modes, logic): under `dynare()` (the driver marks its model, `m.cache[:dynare_driver]`) every
   numerically solved steady state is Dynare's dynare_solve as it is, with options_.solve_algo (4 included): no polishing, no
   fallback search (`_dynare_asis`, `_solve_static(...; asis)`). pydyn does the same (`model._dynare_solve_algo`). The Model API
   (`steady_state(m)` outside dynare()) keeps the polished root.
2. JDyn solved the file's `steady` statement three times: the driver, then each replay of the declarations (`_pf_replay`, called by
   the pfwee setup and solver), each drawing new random initial guesses from the run's stream. Fix: the driver records what each
   `steady` statement computed (parameters, exogenous values in, steady state and parameters out); a replay at the same parameters and
   exogenous values takes that result (Dynare runs the statement once).
3. The terminal steady states of the homotopy (create_scenario): Dynare sets options_.solve_algo = simul.steady_solve_algo (13 here)
   with steady_tolf/steady_tolx/steady_maxit; JDyn used its own default solver (and treated a result far from the guess as a failure:
   a JDyn heuristic). Fix: `steady_solve_algo`, `steady_tolx`, `steady_maxit` are honoured (were "JDyn has one steady-state solver"),
   evaluate_steady_state semantics (the solver's errorflag decides), heuristic removed.
4. solve_algo 13 (block_trust_region MEX, trust_region.f08) in Octave mode: gfortran's NORM2 (running scale from 1), the reference
   dgemv (with beta = 1 for `w = fvec + fjac*p`, as matvecmul_add), dgesv = dgetrf + dgetrs, dgelsd (src/steady_algos.jl); the final
   `maxval(abs(fvec)) > tolf` check skips NaN as gfortran's MAXVAL (JDyn treated any NaN as failure). trust_region.m / dogleg (solve_algo
   4, 9) in Octave mode: liboctave's vector norm, glibc pow for `^2`, reference dgemv, column sums of squares in order.
5. sim1's Newton step `A\b` (600 x 600, nnz 1996): Julia's UMFPACK differs from Octave's in the last bits (1.5e-13 at the first solve).
   New src/octave_sparse.jl: Octave 8.4's sparse backslash (dSparse.cc / MatrixType.cc read): the matrix-type probe (diagonal,
   (permuted) triangular, tridiagonal, banded, hermitian, full; bandden 0.5 with 8.4's formula), the substitution loops, dgtsv/dptsv,
   dgbtrf/dgbtrs (dpbtrf/dpbtrs), the system libumfpack with Octave's Control (defaults, piv_tol 0.1, FIXQ 1, IRSTEP 1 for the solve,
   singular when rcond + 1 == 1), and Octave's singular fallback dmsolve (CXSparse cs_dl_dmperm, square part by UMFPACK again, then
   SuiteSparseQR_min2norm<double,long> as sparse_qr::solve calls it). Libraries opened with dlmopen in their own namespace (their BLAS
   is the reference one). Checked against Octave on 60 random systems (general, banded, tridiagonal, PF-like block tridiagonal,
   triangular, singular): all 60 solutions bit-identical (/tmp/fid3/sp). Not ported: CHOLMOD for a full symmetric positive-diagonal
   sparse matrix (UMFPACK is used; no PF Jacobian has that structure).
   lin_solve.m semantics (both modes, logic): x = 0 when norm(b) < sqrt(eps); non-finite entries set to 0 unless
   allow_nonfinite_values (JDyn returned NaN and kept iterating on NaN).
6. create_scenario's `exoorig*share/shareorig + exobase*(1-share/shareorig)`: JDyn computed exoorig*(share/shareorig) (1 ulp in the
   terminal exogenous value at information period 5, hence a different steady state). Fix: left to right as the .m file.
7. The marginal-linearization extrapolation `endo + (endo - extra)*(1-share)/fallback`: left to right (JDyn grouped (1-share)/fallback).
After: the traces are identical line for line (621 Newton/homotopy lines of pfwee_homotopy_marginal_linearization); oo_.endo_simul,
exo_simul and steady_state bit-identical to the reference store for pfwee_homotopy_marginal_linearization, pfwee_homotopy_marglin_condpaths,
pfwee_homotopy_linearization, pfwee_homotopy_linearization_condpaths, homotopy_linearization_condpaths, homotopy_marglinearization_condpaths,
homotopy_marginal_linearization, homotopy. Acceptance (single files): all six wrong files of the class -> match (pydyn's accept_known
lists homotopy_linearization_condpaths & co. as "Octave's sparse LU last bits (accepted)": that class is now reproduced, the
accept_known entries can go).

## Item 2: bkk_1992 / model_info/bkk -- DONE
- With item 1's changes the steady state of `steady(tolf=1e-6)` was 3.6e-15 from Octave's (22 of 42 entries; before 2e-9). Trace of
  trust_region.m (TR lines): first difference at the first iteration of the 36-variable block, the dogleg's Gauss-Newton step:
  Octave's fjac is a *sparse* matrix (the static_g1 file returns one), so `r \ b` is the sparse backslash (UMFPACK); JDyn used the
  dense LAPACK solve. Fix (Octave mode): `_dogleg_octave(...; sparsejac)` uses `osparse_mldivide` when the Jacobian is the model's
  (dynare_solve with an analytic Jacobian); the block test norm is liboctave's.
- After: every trust_region iteration identical; oo_.steady_state and dr.ghx bit-identical for bkk_1992 and model_info/bkk.
  Acceptance: both match.

## Open / for the sweep
- The driver change (no polishing of numerically solved steady states under dynare()) moves every such steady state to Dynare's
  tolf-stopped point (both modes); expected to fix more files than it breaks (it is Dynare's value), but only the sweep can tell.
- Not in my item list but seen: deterministic_simulations/Solow_no_varexo and simul_ZLB_purely_forward (and the solve_algo_12_14
  folder): sim1_purely_backward/forward.m solve each period with dynare_solve at dynatol.f; JDyn's `_pf_sim1_recursive` runs Newton
  to convergence (1e-5 differences). rbc_det5: bytecode block Newton (pydyn: unresolved).

# m2 progress (branch m2 = origin/main 073d4be + origin/r3)

Rule applied throughout: where Dynare picks a numerical method, JDyn runs it exactly, or an approved equivalent with a once-per-run
warning, or refuses clearly.

## 1. AIM (`aim_solver`)

- `JDynCore/src/aim.jl`: `AIM_first_order_solver.m` and SPAmalg, SPExact_shift, SPNumeric_shift, SPBuild_a, SPEigensystem, SPCopy_w,
  SPReduced_form, SPObstruct (ported from Dynare 7.2's source; pydyn's AIM port was not available in any local clone).
- Wired where Dynare uses it: `stochastic_solvers.m` at order 1 when `aim_solver` is set and the call is not `check` (`first_order(...; aim=:auto)`
  follows the ambient option only for `reduction=:ambient`; check, occbin, pf_functions keep QZ); identification uses AIM too.
- Errors reproduced: `aim_solver` with order >= 2 ("Option "aim_solver" is incompatible with order >= 2"), with `k_order_solver`, with `varexo_det`
  (Dynare would read the undefined `dr.gx`). Info codes 102-105 and 135/145/161-164.
- Bug id `aim-code-to-info`: AIM_first_order_solver.m calls `convertAimCodeToInfo(aimCode)` but the variable is `aimcode`; under
  `replicate_dynare_bugs` JDyn stops with "'aimCode' undefined" (confirmed in Octave), otherwise it returns the intended info code.
- Octave-mode bit identity (sparse product order, no stored zeros so -0.0 reads +0.0, dgeqp3+dorgqr, dgeevx 'B' / dsyev, rcond, UMFPACK):
  54 Octave-run SPAmalg cases and 300 random cases: codes and b bit for bit; the five AIM models: ghx, ghu, eigval bit for bit.

## 2. Order 2 without k_order_solver

- `second_order_dynare` (reduction.jl) is a statement-for-statement port of `dyn_second_order_solver.m` using Dynare's own `gensylv`,
  `sparse_hessian_times_B_kronecker_C` and `A_times_B_kronecker_C`, compiled unchanged into `libjdyn_mex.so` (`deps/korder/build_mex.sh`;
  `jdyn_mex_capi.cc` gained sparse arrays; `mexshim/mex.h`). It is the default order-2 path at every consumer (`solve_decision_rule`).
  The dense Kronecker path remains only when the library is missing, with a once-per-run warning.
- Fields: ghx, ghu, ghxx, ghxu, ghuu, ghs2, fuu (and order_var, state_var, ys, params), the structure the consumers already read.
- Finding (call-by-call trace of ds1, Octave shadow-MEX versus JDyn): all inputs to gensylv were bit-identical and the output differed by
  1.1e-15. Cause: the library was opened in the process's base namespace, where its `liblapack.so.3` / `libblas.so.3` dependencies were
  satisfied by Julia's OpenBLAS (same SONAME, already loaded). It is now opened with `dlmopen` in a namespace of its own (as reflapack.jl does),
  so it runs on netlib LAPACK/BLAS like Dynare's mex files. After that ds1 ghx, ghu, ghxx, ghxu, ghuu, ghs2, fuu are bit-identical to Octave.
  The same applies to the existing Fortran MEX functions (k_order_simul etc.), which share the library and now also run on netlib.
- Build flags: -O3 as in Dynare's build; no -fopenmp on the sylv objects (Dynare builds them without).

## 3. P7 / audit row 82 (order-3 simulate fallback)

Probe: simult_.m runs `k_order_simul` over the folded tensors for unpruned order 3 and order > 3. The only Dynare path that reaches order-3
simulation without tensors is the forecast path (it rebuilds a dr from oo_.dr). Routed: `_dr_dict` now carries `g_i`, `pruning.g_i` and the
counts, and `simulate` always uses the MEX; a decision rule without tensors is an ArgumentError (no Julia formula).

## Tests

`test/test_m2.jl` (in runtests.jl) and, one at a time: test_korder, test_moments_order2, test_nonlinear_estimation, test_identification,
test_r3, test_parity5, test_parity_external, test_parity_varexo_det, test_parity_moments3: all pass, no reference changed, no tolerance changed.

## Acceptance (single ids, --jobs 1, output /home/claude/accept_m2; before = /home/claude/accept_main_6592)

- AIM/* (10 ids, the 5 AIM and their 5 non-AIM twins): match, as before (not bit-identical overall: the residual is variance_decomposition /
  gamma_y at 1e-14, outside the solver; before: same verdict, same non-identical state).
- decision_rules/second_order/ds1, ds2: match (before: match); dr fields bit-identical (test_m2); remaining 1.4e-17 is gamma_y, the moments step.
- decision_rules/second_order/burnside_1: match, now identical=True (before: match, not identical).
- particle/dsge_base_gmf: match, identical=True (before: refused/no record in the 6592 sweep; the r3 5e-11 LIK difference is gone: ghx and ghs2
  now come from Octave's own gensylv path on netlib LAPACK).
- particle/dsge_base_nlkf, dsge_base_sis: match, identical=True (as before). moments/example1_order2_pruning: match (as before).

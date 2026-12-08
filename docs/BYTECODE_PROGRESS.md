# Dynare's bytecode solver in JDyn (branch `bytecode`, 8 Dec 2026)

Task (Jacob): `model(bytecode)` and `model(block, bytecode)` models are simulated and have their steady states solved by Dynare's bytecode
MEX file, reusing Dynare's C++ as pydyn does (pydyn PRs #56 and #60).

## Design

- `JDynCore/deps/bytecode/build.sh` compiles `mex/sources/bytecode` of the Dynare 7.2 source tree unchanged (`-std=gnu++20 -O3`, entry
  point renamed `-DmexFunction=jdyn_mex_bytecode`) with `jdyn_bytecode_mex.cc` (pydyn's in-memory MEX API, cut down to what the bytecode
  sources call, `jdyn_mx_*` / `jdyn_mex_call` for `ccall`) against `stub/mex.h` and links the system `libumfpack` (the library Octave's
  `bytecode.mex` links), BLAS and LAPACK: `libjdyn_bytecode.so`. A separate library from `libjdyn_korder.so` (which is published as a Pkg
  artifact); see the report for the artifact question.
- `src/bytecode.jl`: library loading (`JDYN_BYTECODE_LIB`, else `deps/bytecode/`), Julia values <-> MEX arrays, `M_`/`options_` structs
  (only the fields the MEX file reads), the calls (simulate, evaluate residuals, evaluate one period, block evaluate, static solve and
  evaluate, print), the `model(...)` option detection (macro-expanded .mod text), the block structure of the preprocessor's driver.m (a
  scratch `onlymodel` run), `_bytecode_steady`.
- Wiring: `perfect_foresight.jl` (`_pf_core_bytecode`, `_pf_maxerror`, options `markowitz`, `minimal_solving_periods`,
  `steady_markowitz`, `steady_solve_algo`), `steady.jl` (numerical branch of evaluate_steady_state.m; `dynare_solve` algorithms 1, 12 added),
  `extended_path.jl`, `pf_functions.jl` (`print_bytecode_*_model`), `lbj.jl` (`sim1_lbj.m`), `block_decomposed.jl`
  (`solve_block_decomposed_problem.m`, `solve_one_boundary.m`, `solve_two_boundaries_lbj.m` for stack_solve_algo 1 and 6).

## Status

test/test_bytecode.jl: 89 tests pass (rbc_det5 against Octave, static solvers, markowitz, LBJ, ls2003, stack_solve_algo 2/3). Acceptance verdicts below.

### Decisions

- `markowitz` of the static solve: `steady(markowitz=...)` / `options_.markowitz` reach the MEX file's `solve_algo=5` for bytecode models
  (`_bc_markowitz`); `markowitz` of `steady` moved from harmless to honoured in `option_policy.jl`. Test with pydyn's Octave fixture
  (rbc_det5, `steady(solve_algo=5, markowitz=50)`, 1.2e-13 effect). `check(markowitz=...)` (and any statement but `steady`) still refuses a value other than 0.5.
- `stack_solve_algo` 2 and 3 on the stacked system (non-bytecode models): `src/iter_solvers.jl` is JDyn's own preconditioned restarted
  GMRES (Arnoldi/MGS, left-preconditioned, Octave's stopping rule on the preconditioned residual estimate) and right-preconditioned
  BiCGStab (true relative residual), with `lin_solve.m`'s logic: first Newton step by the exact LU, later steps iterate with the stale
  factorisation (`first_iter_lu`); `block_diagonal_lu` as `block_diagonal_lu_preconditioner.m`; `incomplete_lu` as ILU(0) for type `ilu0`,
  and for `ilutp`/`crout` a UMFPACK LU with factor entries under `droptol` dropped (default 1e-12: nearly complete). Tolerance
  `dynatol.f/norm(b,Inf)/10` unless `iter_tol`, `iter_maxit` min(500, n), `gmres_restart` min(100, n); the error messages for flags 1-4 are Dynare's.
  Chosen over a port of Octave's gmres.m/ilu (Jacob: exactness is a testing tool) and over Krylov.jl/IterativeSolvers.jl/IncompleteLU.jl
  (no new dependency; those packages have no ILUTP with Dynare's options either). A once-per-run warning says the solver is not Octave's.
  Comparison with Octave 8.4 + Dynare 7.2 (rbc_det5 without the bytecode option, 300 periods, default dynatol.f 1e-5; endo_simul max abs difference,
  Newton iterations, final error: JDyn = Octave in every row; test in test/test_bytecode.jl):

  | options | iterations | error (Octave) | max abs path difference |
  |---|---|---|---|
  | stack_solve_algo=0 | 4 | 5.696e-6 | 1.1e-14 |
  | 2, first_iter_lu | 4 | 3.874e-6 | 7.1e-15 |
  | 3, first_iter_lu | 4 | 5.640e-6 | 7.1e-15 |
  | 2, block_diagonal_lu (nperiods=20) | 4 | 4.793e-6 | 1.1e-14 |
  | 2, incomplete_lu (ilutp) | 4 | 5.696e-6 | 7.1e-15 |
  | 3, incomplete_lu (ilutp) | 4 | 5.696e-6 | 1.1e-14 |
  | 3, block_diagonal_lu (nperiods=20) | error in both: "Maximum number of iterations exceeded in GMRES/BiCGStab" | | |

  The solutions agree with the stale-factorisation iterates of Octave to rounding on this model because the inner solves converge to
  the tolerance in about the same number of steps; the claim is only for these runs, not for models where gmres.m's Arnoldi estimate
  and JDyn's would stop at different inner iterations.
- `stack_solve_algo` 7 and 8-10 for non-bytecode models: unchanged (stacked Newton with the existing warning; 7 results match).


### Acceptance (one file at a time, merged branch, ACCEPT_TAG=bc, 8 Dec)

match (before this branch in brackets where it was not a match): deterministic_simulations/rbc_det, rbc_det1, rbc_det2, rbc_det3, rbc_det4,
rbc_det5 (wrong 5.3e-5), rbc_det6, rbc_det_exo_lag_2a, 2b, 2c, lbj/rbc, ramst_block_mfs1, ramst_pf_controlled_paths_lbj,
rbc_det_stack_solve_algo_7, _exo_lag, _exo_lead; block_bytecode/ireland (wrong 5.2e-6), lola_solve_one_boundary, _mfs1, _mfs2, _mfs3;
stat_functions/ramst_normcdf_and_friends_bytecode; optimal_policy/neo_ramsey_det_bytecode; steady_state_operator/bytecode_test;
steady_state/example1_block_trust_region.

partial: ep/rbc_bytecode: steady states and extended_path.status match; endo_simul and exo_simul are random-number dependent
(the comparison tool now skips them), so the extended-path paths of this file are not compared with Octave's.

wrong: model_diagnostics/example2_block_model_diag, steady_state 5.5e-3 as in the earlier sweep (non-bytecode `model(block)`; not part of this work).

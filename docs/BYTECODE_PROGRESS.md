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

Verification (Julia runs) pending at the time of writing: all of the Julia code below was written while the machine was closed to
Julia processes, and is tested only through the Python ctypes harness (rbc_det5 against Octave to 1e-15). Results are added here.

### Decisions

- `markowitz` of the static solve: `steady(markowitz=...)` / `options_.markowitz` reach the MEX file's `solve_algo=5` for bytecode models
  (`_bc_markowitz`); `markowitz` of `steady` moved from harmless to honoured in `option_policy.jl`. Test with pydyn's Octave fixture
  (rbc_det5, `steady(solve_algo=5, markowitz=50)`, 1.2e-13 effect). `check(markowitz=...)` is still classed harmless (not honoured).
- `stack_solve_algo` 2 and 3 on the stacked system (non-bytecode models): `src/iter_solvers.jl` is JDyn's own preconditioned restarted
  GMRES (Arnoldi/MGS, left-preconditioned, Octave's stopping rule on the preconditioned residual estimate) and right-preconditioned
  BiCGStab (true relative residual), with `lin_solve.m`'s logic: first Newton step by the exact LU, later steps iterate with the stale
  factorisation (`first_iter_lu`); `block_diagonal_lu` as `block_diagonal_lu_preconditioner.m`; `incomplete_lu` as ILU(0) for type `ilu0`,
  and for `ilutp`/`crout` a UMFPACK LU with factor entries under `droptol` dropped (default 1e-12: nearly complete). Tolerance
  `dynatol.f/norm(b,Inf)/10` unless `iter_tol`, `iter_maxit` min(500, n), `gmres_restart` min(100, n); the error messages for flags 1-4 are Dynare's.
  Chosen over a port of Octave's gmres.m/ilu (Jacob: exactness is a testing tool) and over Krylov.jl/IterativeSolvers.jl/IncompleteLU.jl
  (no new dependency; those packages have no ILUTP with Dynare's options either). A once-per-run warning says the solver is not Octave's.
  The comparison with Octave (iterations, residual, paths) is still to be run and recorded here.
- `stack_solve_algo` 7 and 8-10 for non-bytecode models: unchanged (stacked Newton with the existing warning; 7 results match).


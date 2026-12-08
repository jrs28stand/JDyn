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

See the final report of the session; this file is updated as things are verified.

# Blocks round (9 Dec): `model(block)` without bytecode, block by block (branch `blocks`, from origin/main 393110f)

Task (Jacob, 9 Dec 12:45): handle `model(block)` WITHOUT bytecode as pydyn does (#69): run the preprocessor's per-block MATLAB functions
`+<fname>/+block/dynamic_<k>.m` / `static_<k>.m` through the ported Dynare block solvers, compiled once per block.

## Plan / status
1. Block functions: `_bytecode_scratch` (onlymodel run, MATLAB language) already writes `+fname/+block/*.m`; `block_functions(m)`
   (src/block_mfile.jl) caches parsed structure + interpreter caller; `block_compile_function` (src/block_compile.jl) translates a
   straight-line file once into a Julia function (chunks of 150 statements, `invokelatest`), fallback = interpreter (closure compiler).
   Status: written, not yet run (the ports6 suite was running: no Julia until the slot was free).
2. Wiring: `_pf_core` -> `_pf_core_block` -> `solve_block_decomposed_problem_mfile` (types 1/2 evaluate, 3/4/6/7 `solve_one_boundary`
   with sparse Jacobians (algo 0, 1, 6, 4), 5/8 `solve_two_boundaries_lbj` (algo 1, 6) or `solve_two_boundaries_stacked` + the MEX
   `perfect_foresight_block_problem` (algo 0, 4)). Refused: stack_solve_algo 2, 3, 8, 9, 10 (iterative/ParU/PARDISO); 7 is Dynare's own
   "not implemented" error. EP order 0 with a block model now goes through `_pf_core`.
3. Verification: see below (filled in as it is done).


## State at the stop (9 Dec, credits ran out; WIP commit on branch `blocks`)

### Written and working
- src/block_mfile.jl: `block_functions(m)` (cached per Model; scratch onlymodel run gives `+fname/+block/{dynamic,static}_k.m`), `_bf_eval`,
  `_bd_block_problem` (the MEX perfect_foresight_block_problem, complex elements -> NaN via the `_OC` complex variant), 
  `_bd_solve_two_boundaries_stacked` (algo 0, 4), `solve_block_decomposed_problem_mfile` (types 1/2, 3/4/6/7 one boundary with sparse
  Jacobians and algo 0/1/6/4, 5/8 LBJ or stacked). `_pf_core` -> `_pf_core_block` (perfect_foresight.jl); EP order 0 skips its fast path for block
  models. Refused: stack_solve_algo 2, 3, 8, 9, 10; 7 gives Dynare's own error.
- src/block_compile.jl: straight-line block files translated once to Julia (chunks of 150 statements, fixed 7-array signature, invokelatest);
  evaluation blocks (`[y,T]`) too; static files too (`_block_steady` in time_recursive.jl now uses `_bf_eval(:static)`); complex variant on `_OC`.
  `JDYN_BLOCK_COMPILE=0` disables; `JDYN_BLOCK_COMPILE_VERBOSE=1` says why a file is not compiled.
- getPowerDeriv builtin now uses the interpreter's `_pow` and MATLAB round (was Julia `^`/round): fidelity fix, may matter for example2_block_model_diag.
- block_solve_one_boundary got algo 4 (lnsrch1 with solve_tolx), sparse-aware solves (`_bd_backslash`, `_bd_det`, sparse `_bd_lin_solve`).

### Verified (Octave 8.4 ground truth, Octave mode)
- Block functions bit-identical interpreter == compiled == Octave (random inputs, tools in /tmp/blkchk, not committed: check.jl + check_blocks.m):
  ramst_block_mfs1 6/6, ireland 8/8, fs2000 14/14, ramst_static_tag_block 4/4, steady_state_operator/block 6/6, example2_block_model_diag 4/4,
  initval_endval_test 4/4, rbc_det1 5/5, walsh1 5/5 (inputs exp(y)<1 range). lola mfs3: 4 of 6 blocks only (others give complex values in Octave
  on random inputs: need REAL inputs logged from a run; not done).
- Paths: ramst_block_mfs1 oo_.endo_simul 1010/1010 bit-identical to Octave; lola_solve_one_boundary 36195/36195 bit-identical.

### OPEN: performance not yet achieved
- Second dynare() on lola_solve_one_boundary takes ~50 s (before the change: ~24 s). The block solves themselves are ~2 s per solve
  (timers BLOCK_TIMERS in block_mfile.jl, to remove); the rest is elsewhere: the profile showed time inside `_pf_homotopy` (many repeated block solves,
  each with its own osparse UMFPACK of the 14375 system) and, before the signature fix, the chunk calls. Next: profile again (flat profile saved
  with Profile.print(format=:flat); do NOT use :tree, it hangs), check how many homotopy steps/solves occur, cache compiled functions globally
  (keyed by file text + pattern) so a second Model reuses them (compile is ~2 s dynamic + 2 s static per Model now), and compare with the old 24 s.
- Not done: acceptance single ids (lola*, ramst_block_mfs1, initval_endval_blocks, ramst_static_tag_block, walsh1_ssm_block, steady_state_operator/block,
  example2_block_model_diag, kalman/block/fs2000*, ireland), tests/test_blocks.jl + runtests.jl entry, second-call timings of lola and _mfs3, the suite.
- Remove the temporary @_btime timers before merging. Decisions for Jacob: refusing algo 2/3 on block models (pydyn runs them via scipy); lnsrch1 uses
  options_.solve_tolx (pydyn passes dynatol.x); complex values in one-boundary/LBJ paths are refused (only the stacked MEX path emulates cmplxToReal).

## State after the resume (15 Dec)

- stack_solve_algo 2/3 on block models are NOT refused: they use JDyn's own GMRES/BiCGStab with lin_solve.m's preconditioners (`_bd_lin_step`), with the once-per-run "not Octave's solver" warning. Algo 5, 7 (and 8) are refused as in Dynare.
- The algo-4 line search keeps `options_.solve_tolx` as in Dynare 7.2 (pydyn passes dynatol.x); see the comment in `solve_block_decomposed_problem_mfile`.
- Compiled block functions are cached globally, keyed by (file text, sparsity pattern): a second `dynare()` reuses them. Chunk functions have a fixed concretely typed signature (no splat dispatch).
- Timers removed. `test/test_blocks.jl` added (32 tests) and listed in `test/runtests.jl`.
- Second `dynare()` timings (acceptance worker, `second_s`): lola_solve_one_boundary_mfs3 12.1 s (first 48.5 s); ramst_block_mfs1 0.24 s; ireland 0.26 s; kalman/block/fs2000 2.7 s. Before: lola ~24 s with the full stacked system (~50 s with the first uncached compiled version). Remaining cost: UMFPACK emulation (`osparse_mldivide`, ~4 s), model load, Dynare's own homotopy repeats.
- Single-id acceptance (Octave mode): all `match` for ramst_block_mfs1, ramst_static_tag_block, walsh1_ssm_block, steady_state_operator/block, example2_block_model_diag (closed), initval_endval_test, histval_initval_test, block_bytecode/ireland, block_bytecode/lola_solve_one_boundary_mfs3 entry, kalman/block/fs2000, fs2000_missing_data, example1_block_trust_region (only ignored rows: dr.sdim noise, optimiser bookkeeping).
- Open: lola mfs3's complex-prone blocks were not checked bitwise on random inputs (Octave itself goes complex); only through the path result (match).
- Plain lola_solve_one_boundary (no mfs) second `dynare()`: 13.8 s (profile run, Octave mode, process-local, before the final tidy-ups); the acceptance entry only recorded mfs3 (12.1 s) because lola, mfs1, mfs2 are set-up runs of that entry and have no verdict of their own. Not re-timed separately.
- Per-id verdicts (single-id acceptance, all `match`): ramst_block_mfs1, ramst_static_tag_block, walsh1_ssm_block, steady_state_operator/block, example2_block_model_diag, initval_endval_test, histval_initval_test, ireland, lola_solve_one_boundary_mfs3 (entry), kalman/block/fs2000, kalman/block/fs2000_missing_data, example1_block_trust_region.

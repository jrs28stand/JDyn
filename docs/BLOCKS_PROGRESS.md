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

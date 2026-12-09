# JDyn compile round (9 Dec): compiled MATLAB for hot user functions

Branch `compile` (from origin/main 062addf). Log kept current; see the end for results.

## Findings that shaped the design
- JDyn does NOT interpret the preprocessor's `+<fname>/+block/dynamic_<k>.m` or its `steadystate.m`: the Julia language output of the
  preprocessor is loaded (model.jl `load_model_functions`), a `steady_state_model` block is already compiled Julia
  (`m.fns.steady_state`, steady.jl), and `model(block)` without `bytecode` is refused (block_decomposed.jl header). So targets 2 and 3 of
  the brief (pydyn's block and derivative files) have no JDyn counterpart; there is nothing to translate.
- The interpreter runs only user-written MATLAB: `<name>_steadystate.m` (`SteadyStateFile`, session.jl; 7 files in the Dynare tests and
  examples, none inside an estimation loop in the corpus), helper functions of `steady_state_model` (`mfuns`), prior-restriction files,
  `.m` functions called from .mod code, and anonymous functions (fzero/fsolve callbacks).
- Those files are not straight-line: they use `for` loops with `eval([name ' = M_.params(' int2str(ii) ');'])`, `try/catch`, `return`,
  `fzero(@(x) ...)`. A straight-line-only translator would translate none of them, so the compiler handles every node kind that it
  can mirror exactly and leaves the others to the interpreter node by node.

## Design (JDynCore/src/matlab/compile.jl)
Closure compiler: each syntax node becomes a Julia closure `(I, sc) -> value` that calls the same primitives as `ev`/`mexec` (plus, times,
power, mindex, mcall, setvar, truth, ...) in the same order, with the same `tick` per statement and loop pass, the same `end` stack and error
texts. No arithmetic is re-implemented, so the results are bit-identical in both modes by construction; per node it falls back to the
interpreter (`ev`, `ev_multi`, `mexec`) for kinds it does not mirror (FieldE, RangeE, brace IndexE, TryS, SwitchS, ReturnS, command
syntax, struct/cell element assignment, ...). Name resolution (variable / local function / `.m` file / builtin / LAZY) stays dynamic.
- Compiled when a function (or anonymous-function body) has been called `JDYN_COMPILE_THRESHOLD` times (default 3).
- Cache: compiled closures by syntax-node identity; parsed function files by path, re-read and compared as text on every use (an edited file
  is re-parsed, its closures are new); `clear_compiled_matlab!()` is called by `clear_caches!()`/`release!()`.
- Switch: `JDYN_COMPILE_MATLAB=0` or `JDynCore.set_compile_matlab!(false)` (also turns the parse cache off).
- No world-age issue: plain closures, no `eval`.
- Verification mode `JDYN_COMPILE_VERIFY=1`: every compiled call is also run by the interpreter on a copy of the scope; local variables, step count
  and error are compared bit for bit and differences are logged in `JDynCore.VERIFY_LOG`.
- Interpreter-level exact speedups shared by both paths: `ev_arglist` without the per-argument vector, `mindex(::Cell, scalar)` without the index array.

## Results (9 Dec)
Differential evidence (test/compile_harness.jl, test/test_compile.jl):
- 7 `_steadystate.m` files of the Dynare tests/examples (nk_baseline, nk_ramsey_steady_file, walsh1_old_ss, expectation_ss_old + helper-based
  collard/rbcii variants): base parameters plus 12 perturbed sets plus one outside the domain, interpreted vs compiled, first and second pass,
  default and Octave mode: 0 differences (ys, params, error texts bit for bit).
- Synthetic function files (arithmetic, loops, break/continue, switch, try/catch, nargin/varargin, anonymous functions, fzero, cells, structs,
  error paths): 196 checks, outputs, error texts and interpreter step counts identical in both modes; verify mode: 0 differences.
- Nodes: 833 translated vs 15 left to the interpreter (nk_baseline: IndexE with braces, RangeE, FieldE, TryS, ReturnS).
Acceptance (single ids, jobs 1; compile on vs JDYN_COMPILE_MATLAB=0): nk_baseline, nk_ramsey_steady_file, walsh1_old_ss,
expectation_ss_old, ep/rbcii_MCP, collard_2001_analytical_steady_state, optimizers/fs2000_w, Gali_2015 (prior restrictions), lola_solve_one_boundary_mfs3:
all 9 `match` in both runs, every compared row identical (only timing fields differ); a third run with JDYN_COMPILE_VERIFY=1: no mismatch warning.
Timing (shared machine, noisy): loop-heavy scalar function 0.33-0.40 -> 0.10-0.15 ms/call (3-4x); nk_baseline steady-state file 3.3 -> 2.4-2.8 ms (1.3x,
dominated by the eval-string loop and fzero in builtins); rbcii/walsh1/expectation steady states 0.1-0.5 ms with no measurable change (fixed
call overhead); second dynare() call of an fs2000 estimation with an eval-style `_steadystate.m` (MH 1500): 4.2-5.7 s with and without, no
measurable difference (the file is ~8% of the run). Compile cost: closure construction ~ms per function; first use in a fresh session ~0.7 s of Julia JIT for the closures.

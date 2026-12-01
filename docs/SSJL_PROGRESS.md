# Julia steady-state files (`<modname>_steadystate.jl`): progress

Branch `ssjl` (from main 2901c42). Status: done. Full suite (default workload): all passed.

## What was built
- `src/steadystate_jl.jl` (included after `matlab/session.jl`): `SteadyStateJl(path)`, a callable `f(model, params, exo)` like
  `SteadyStateFile`. It `include`s the file once into `Module(:SteadyStateFile)` (+ `using LinearAlgebra`), picks the form by
  `hasmethod` (Dynare's `(ys, exo, M_, options_)` with `Vector{Float64}, Vector{Float64}, MStruct, MStruct`, else
  `(model, params, exo)`), and calls `steadystate` through `Base.invokelatest` (world age).
  Dynare's form gets the same `Host`/`snapshot` M_ and options_ and the same initval `ys` as the interpreted `.m` path; `check != 0`
  and a wrong-length `params` raise the same `SteadyStateError`s. The JDyn form returns whatever the file returns, and the
  generic post-processing in `_steady_state` / `_evaluate_steady_state_file` (auxiliary variables, shorter `ys`, params) applies.
- Errors in the file (load or call) become `SteadyStateError("<file>, line N: ...")` (line from the backtrace / LoadError).
- `src/model.jl`: `m.steady_state_file` holds the `.jl` path when `<name>_steadystate.jl` exists (so every existing
  `steady_state_file !== nothing` test, Ramsey, homotopy, `_analytical`, works unchanged); `.jl` beats `.m`, with one `@warn`
  naming both unless a keyword function / `steady_state_model` block overrides the files anyway.
- `src/steady.jl`: `steady_state_file_fn` builds `SteadyStateJl` for a `.jl` path (cached in `m.cache[:ssfile]`).
- `src/estimation.jl` (`empty!(m.cache)` after setting parameters) keeps `:ssfile`, so the file is not re-included per likelihood.
- `src/matlab/session.jl` `ss_params`: a `.jl` file may change any parameter (no `.m` parsing).

## Precedence
`steady_state_fn=` keyword > `steady_state_model` block > `_steadystate.jl` > `_steadystate.m` (> numerical solve).

## Tests
`test/test_steadystate_jl.jl` (registered in `test/runtests.jl`): .jl vs .m identical steady state / ghx / ghu and params,
parameter set by the file reaches `M_.params` and follows changes, included once into a private module, estimation
likelihood at 3 vectors vs .m, both files -> .jl with the warning, block wins, keyword wins, JDyn form, errors naming
file and line (run time, load time, top level, missing `steadystate`, no method), `check=1` failure (also in an estimation),
`dynare()` and a `run_matlab` driver with a `set_param_value` + `stoch_simul` loop.

## Open
- No dedicated Ramsey/identification test (they share `steady_state_file_fn`; Ramsey path reviewed by reading).

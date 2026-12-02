# JDyn

Dynare models in Julia, from the same `.mod` files as MATLAB/Octave Dynare, including the MATLAB code
people write between Dynare statements. No MATLAB or Octave is needed at run time.

JDyn is the Julia counterpart of [pydyn](https://github.com/jrs28stand/pydyn) and is validated against the
same Dynare 7.2 reference results. It is an independent project, not affiliated with the Dynare Team; for
the Dynare team's own Julia implementation see [Dynare.jl](https://github.com/DynareJulia/Dynare.jl),
which uses a Julia-flavoured syntax in `.mod` files.

**Status (2026-11-21): orders 1 to 3, OccBin, perfect foresight and first-order estimation.**
Calibration, steady state, decision rules at orders 1 to 3, IRFs, simulation, moments (order 2 theoretical
moments, plain and pruned), OccBin (simulation and IRFs, one and two constraints), perfect foresight
(`perfect_foresight(m)`: stacked Newton, homotopy, complementarity, expectation errors) and first-order
estimation (priors, Kalman likelihood, posterior mode with mode_compute 0, 3 (Octave's fminunc), 4, 5 (also with optim Hessian 0/2), 7 (Octave's fminsearch), 8, 9 (Dynare's cmaes.m, draw for draw with Octave's RNG), 2 (simulated annealing), 10 (simpsa; Dynare's multiple-contraction bug only under replicate_dynare_bugs), 101 (solvopt, numerical gradients) -- 2, 10 and 101 replay Dynare's .m calls one for one under Octave's RNG; additional_optimizer_steps, estimated_params_remove, the geweke / Raftery-Lewis options, MCMC_jumping_covariance, the ME variance decompositions and the prior_function / posterior_function statements are supported; 1 is refused, Metropolis-Hastings) are implemented and checked
against Dynare 7.2; the Kalman smoother and shock decompositions are not yet. See [docs/STATUS.md](docs/STATUS.md).

## How it works

1. The Dynare 7.2 preprocessor (C++) reads the `.mod` file and writes JSON (symbols, statements) plus Julia
   code for the residuals and derivatives of the model (`language=julia`, up to third order).
2. JDyn runs the statements in order. MATLAB lines in the `.mod` file (calibration code, loops,
   `set_param_value`, `M_.params(i) = ...`, helper functions, `_steadystate.m` files) go through a
   MATLAB-subset interpreter. Code it cannot follow is refused with an error when it could change the
   model, and skipped with a warning otherwise; it never silently gives a different calibration.
3. The numerical work (steady state, QZ-based first-order solution as Dynare's `dyn_first_order_solver`,
   Lyapunov-based moments) is in Julia. Orders 2 and 3 use Dynare's own C++ k-order library (see below).

## Requirements

- Julia 1.10 or later (tested with 1.12).
- The Dynare 7.2 preprocessor, built from the Dynare 7.2 sources without Octave or MATLAB:

```sh
curl -fLO http://archive.ubuntu.com/ubuntu/pool/universe/d/dynare/dynare_7.2.orig.tar.xz
mkdir -p dynare-7.2 && tar -xf dynare_7.2.orig.tar.xz -C dynare-7.2 --strip-components=1
cd dynare-7.2/preprocessor && meson setup --buildtype=release ../../pp && meson compile -C ../../pp
export DYNARE_PREPROCESSOR=$PWD/../../pp/src/dynare-preprocessor
```

(build dependencies on Ubuntu: `g++ meson ninja-build flex libfl-dev bison libboost-dev`).

### Higher order (optional): Dynare's k-order library

Decision rules at orders 2 and 3 are computed by Dynare's own C++ library (`libkorder`, the code behind
`k_order_solver`), through a small C API in `deps/korder/` that is called with `ccall`.

**On x86_64 Windows and Linux (glibc 2.38 or newer) nothing needs building:** `Pkg.add` downloads a prebuilt copy
with its own OpenBLAS (artifact `korder` in `Artifacts.toml`; tarballs on the repository's `binaries` branch).
Elsewhere, or to use your own build, build it once from the Dynare 7.2 source tree, without MATLAB or Octave:

```sh
deps/korder/build.sh /path/to/dynare-7.2           # Linux/macOS: needs g++ >= 13 (C++20, OpenMP), BLAS and LAPACK
deps/korder/build_windows.sh /path/to/dynare-7.2   # Windows (MSYS2 MINGW64 shell), or cross-compiled; see the script
```

JDyn looks for the library at the `library=` keyword of `k_order`, then the environment variable `JDYN_KORDER_LIB`,
then `deps/korder/`, then the downloaded copy, and raises a `KOrderError` with these instructions if none is found.
Order 1 needs no library. To publish a new prebuilt version: `tools/make_korder_artifacts.jl`.

**The preprocessor.** JDyn uses the `dynare-preprocessor` from your Dynare 7.2 install. It looks at
`DYNARE_PREPROCESSOR`, then a path saved with `JDyn.set_preprocessor(path)` (kept in `~/.julia/prefs/JDyn.toml`),
then the PATH, then (Windows) a Dynare install under `C:\dynare`. If none is found in an interactive session, it
asks for the path once and saves it.

```julia
m = JDyn.load("model.mod"; output="third")     # derivatives up to order 3 (the .mod file's `order` is used otherwise)
dr = k_order(m; order=3)                        # Dict of oo_.dr fields: ghx ghu ghxx ghxu ghuu ghs2 ghxxx ghxxu ghxuu ghuuu ghxss ghuss
y = simulate(dr, shocks; order=3, pruning=true)
irf(dr, impulse; Sigma_e=m.Sigma_e, periods=40, order=2, pruning=true)    # generalised IRF (Dynare's irf.m)
stoch_simul_moments(m)                          # at the .mod file's order (Dynare's default is 2), solving as needed
```

## Use

**As in MATLAB.** `@dynare` runs a `.mod` file the way `dynare model` does in MATLAB and leaves `M_`, `options_`,
`oo_` and the file's MATLAB variables in your session:

```julia
using JDyn
@dynare "model.mod"                    # or @dynare "model.mod" plots=true extra_args=["-Dx=1"]
oo_.dr.ghx, oo_.steady_state, oo_.irfs.y_e, M_.params

ws = dynare("model.mod")               # the same, returning the workspace without defining globals
to_workspace(ws)                       # ...and defining them later
```

**MATLAB driver scripts.** A script that calibrates, calls Dynare and post-processes the results runs as it is:

```julia
@run_matlab "driver.m"                 # or r = run_matlab("driver.m"; plots=true): r.vars, r.workspaces
```

Inside the script, `dynare model [noclearall] [-Dname=value ...]` (command or function syntax) runs the `.mod` file
and leaves `M_`, `options_`, `oo_` and the file's variables in the script's workspace. As in Dynare, the script's
variables are cleared first unless `noclearall` is given; with it, the `.mod` file's MATLAB lines can use them (e.g.
`set_param_value('rho', rho_val);`). Afterwards the script's variables are defined in your session. After `dynare`, the
script can change parameters and re-solve without re-running the file: `set_param_value('rho', x)`, edits such as
`M_.params(3) = x`, `[info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, var_list)` (or `stoch_simul(var_list)`),
`steady` and `steady_` act on the last model run. So do Dynare's other commands, under the names and signatures
Dynare 7.2's own driver uses: `oo_recursive_ = dynare_estimation(var_list)`, `evaluate_smoother('calibration', ...)`,
`oo_.forecast = forecasts.run(var_list, M_, options_, oo_, 'simul')`, `[eigenvalues_, result, info] = check(M_,
options_, oo_)`, `oo_ = perfect_foresight_setup(M_, options_, oo_)` / `perfect_foresight_solver` (and the
expectation-errors variants), `[oo_.dr, oo_.occbin.simul] = occbin.solver(...)`, `discretionary_policy`,
`[dr, info, params] = resol(check_flag, M_, options_, dr_in, ys, xs, xds)` (Dynare 7.2's signature; solves at the current `M_.params`, returns the rules without storing them), `[info, oo_, options_, M_] = osr.run(M_, options_, oo_, var_list, params)` (the call the preprocessor writes; the legacy `i_var, W` form is refused), `oo_.conditional_forecast = conditional_forecasts.run(M_, options_, oo_, bayestopt_, estim_params_, constrained_paths, constrained_vars, options_cond_fcst)` (estimated parameters come from `oo_` and the file's `estimated_params`, not from the `bayestopt_`/`estim_params_` arguments; a numeric `parameter_set` is refused), `[oo_, ts] = perfect_foresight_solver(...)` (the second output is the simulation's dseries),
`evaluate_planner_objective`, the backward-model and extended-path functions and `send_*_to_workspace`. Options the
script sets in `options_` (e.g. `options_.mh_replic = 2000;`) are used. MATLAB code the interpreter cannot follow
stops with an error naming it.

MATLAB graphics in scripts, helper functions and the MATLAB lines of `.mod` files (`figure`, `subplot`, `tiledlayout`/`nexttile`,
`plot` with LineSpec strings and `LineWidth`/`Color`/`LineStyle`/`Marker`/`DisplayName` pairs, `bar`, `area`, `scatter`, `stairs`,
`semilogx/y`, `loglog`, `line`, `yline`, `xline`, `text`, `hold`, `title`, `xlabel`, `ylabel`, `legend` (with `'Location'`), `grid`,
`axis`, `xlim`, `ylim`, `xticks`, `sgtitle`, `clf`, `close`, `gcf`/`gca`, `get`/`set` of the properties above, `print`, `saveas`,
`exportgraphics`; command syntax such as `hold on` or `print -dpng f.png` works) build a figure model. Handles behave as in
Octave (figures are 1, 2, ...; other objects negative fractions). With `using Plots` the figures are drawn by Plots.jl, and
`print('-dpng'|'-dpdf'|'-depsc'|'-dsvg', f)`, `saveas(gcf, f)` and `exportgraphics` write png, pdf, eps or svg files; without Plots
nothing is drawn, the state is kept, and `print`/`saveas` stop with a message asking for `using Plots` (in a `.mod` file's MATLAB
lines they only warn). `run_matlab(...; graphics=:auto|:display|:files|:off)` (also a keyword of `dynare`) controls display:
`:auto` shows figures at `drawnow`/`pause`/the end when the session is interactive and Plots is loaded, `:display` always,
`:files` only writes requested files, `:off` neither. The figure model is returned as `r.figures`. Calls outside this subset
(surf, hist, colormap, annotation, ...) are skipped with one warning per name; ones whose output would be a computed
value (`hist` with outputs, `xlim` or `axis` returning limits, `get` of automatic limits) are refused. Graphics never change results.

Figures (as MATLAB/Octave Dynare, which makes figures unless `nograph`, shows them unless `nodisplay` and saves them in `graph_format`).
`dynare(file; plots=false, display=:auto)` and the re-run commands (`stoch_simul!`, `estimation!`, `calib_smoother!`, `forecast!`,
`conditional_forecast!`) follow one rule:
- Figures are made when `plots=true` or `display` resolves to true, unless the statement or `options_` says `nograph`.
- They are written to `<fname>/graphs/` (`<fname>/Output` for Bayesian IRFs) in `graph_format` only with `plots=true` (default
  `false`: loops of runs write nothing); showing never writes files.
- They are shown when `display` resolves to true, unless `nodisplay` (statement option or `options_.nodisplay = 1` in the file's
  MATLAB lines). `display=true` / `false` as given; `display=:auto` (default) shows only in an interactive session
  (`isinteractive()`: the REPL, VS Code; not scripts, the test suite or the acceptance worker). So an interactive
  `dynare("m.mod")` pops its figures up like Dynare and a script writes and shows nothing. Pass `display=false` in loops of re-runs.
- Re-run commands draw only when asked (`plots=true` or `display=true`/`:auto`); `plots`/`display` left out draw nothing.
- With Plots.jl loaded a figure is `display`ed (GR window in the REPL, VS Code's plot pane) and files may be svg, png, pdf or eps;
  without it the built-in SVG is written to a temporary folder and opened in the system viewer (`cmd /c start` on Windows, `open`
  on macOS, `xdg-open` on Linux; if none exists one warning and the run goes on). `plots_backend=:svg` forces the built-in SVG
  and viewer, `:plots` Plots.jl.
- The MATLAB-code figures of a `.mod` file or driver script (`figure`, `plot`, ...) take `display` too: `true` is
  `graphics=:display`, `false` is `graphics=:files`; they are shown only with Plots.jl (no SVG fallback yet).

**Model API.**

```julia
using JDyn
m = JDyn.load("model.mod")            # preprocess and run the statements of the file
ys, params = steady_state(m)
sol = first_order(m)                   # FirstOrderSolution: y - ys = G (y(-1) - ys) + H u
ghx(sol), ghu(sol)                     # Dynare's oo_.dr.ghx / ghu (decision-rule order)
irf(sol, [0.01, 0.0]; periods=40)      # deviations, (periods, n_endo)
mom = stoch_simul_moments(m)           # what stoch_simul reports (order 1)

res = JDyn.irf_figures(m, sol)         # Dynare's IRF figures as data (shocks, variables, threshold rules)
JDyn.write_csv("irfs.csv", JDyn.irf_table(res))   # tidy: shock,variable,period,value,order (for ggplot2)
plot_irfs(m, sol; nograph=false)       # SVG files; with `using Plots` loaded, also PNG/PDF/EPS

res = perfect_foresight(m)             # perfect_foresight_setup + _solver of the .mod file; Dynare's oo_.endo_simul layout
res.endo_simul, res.exo_simul, res.iterations, res.max_residual
res["k"]                               # path of one variable (initial condition, periods, terminal condition)

# parameter loops without re-running the preprocessor
for b in 0.98:0.005:0.995
    set_param!(m, "beta", b)
    sol = first_order(m)
end
```

`Model(...; steady_state_fn=f)` and `functions=Dict("helper" => f)` replace a `_steadystate.m` file or
MATLAB helper functions with Julia code when wanted.

### `<modname>_steadystate.jl`

A file `<modname>_steadystate.jl` next to the `.mod` file is a Julia steady-state file, used wherever a
`_steadystate.m` file is (loading, `dynare()`, estimation, Ramsey, identification, `set_param_value` loops,
`run_matlab`). It is `include`d once per model into its own module (with `using LinearAlgebra`) and defines
`steadystate`, either in Dynare's form, so a `.m` file ports mechanically, or in the `steady_state_fn` form:

```julia
# nk_steadystate.jl -- Dynare's form: steadystate(ys, exo, M_, options_) -> (ys, params, check)
function steadystate(ys, exo, M_, options_)
    alpha, beta, delta, A = M_.params           # M_.params, M_.param_names, ... as in MATLAB
    params = vec(copy(M_.params))
    check = 0                                   # check != 0: failure, as in Dynare
    k = 10.0
    A = (1/beta - 1 + delta)/(alpha*k^(alpha-1))
    y = A*k^alpha
    c = y - delta*k
    params[4] = A                               # parameters the file sets (returned: they become M_.params)
    ys[1:3] = [y, c, k]                         # declaration order (auxiliary variables are filled in by JDyn)
    return ys, params, check
end
# or, JDyn's form:  steadystate(model, params, exo) -> ys   or   (ys, params)
```

Precedence: `steady_state_fn=` keyword, then a `steady_state_model` block, then `_steadystate.jl`, then
`_steadystate.m` (when both files exist the `.jl` is used and one warning names both). An error in the file is a
`SteadyStateError` naming the file and line.

## Dynare bugs JDyn corrects

Where Dynare 7.2 has a known bug, JDyn gives the corrected result by default; `dynare(...; replicate_dynare_bugs=true)` (or the same
keyword to `smooth`) reproduces Dynare's output instead. The list (more detail in docs/STATUS.md):

- Multivariate diffuse smoother (`kalman_algo=3`) when a period of the diffuse phase has no observation or a zero `F_inf`: Dynare drops
  terms of the backward recursion; JDyn uses the textbook recursion (equal to Dynare's `kalman_algo=4`).
- `filter_initial_state`: Dynare centres the smoothed period-0 state on `T a` instead of the prescribed `a` (later periods unaffected);
  with the diffuse filter it also applies `T` twice to the prescribed state (`T T a` as the first forecast).
- `forecast` after estimation with `prefilter` or `observation_trends`: Dynare adds the data mean / trend to the mean forecast of the
  observed variables but not to `HPDinf` / `HPDsup` (the interval is centred on the steady state); JDyn shifts the interval with the mean.
- `mh_recover`: Dynare stores the acceptance ratio in `record.FunctionEvalPerIteration` of a recovered chain (history file); JDyn stores
  the function evaluations per iteration.
- `oo_.posterior.metropolis.mean` (GetPosteriorMeanVariance.m): when the kept part of a draws file is a single draw, Dynare adds
  `sum(x2)'` (a scalar, the sum over the parameters) to every element of the mean; JDyn adds the vector of draws.
- OccBin and further defects listed in docs/STATUS.md (`simul_check_ahead_periods`, `occbin.irf`, `occbin_write_regimes(periods=...)`, ...).

## Tests

`julia --project=. test/runtests.jl` (about 4 minutes). The references are pydyn's (Dynare 7.2 run under
Octave): set `JDYN_REF` to pydyn's `reference/` folder, `JDYN_DYNARE_SRC` to the Dynare 7.2 source tree
(its `examples/` and `tests/` are used) and `DYNARE_PREPROCESSOR` to the preprocessor.

## Memory

Julia never frees compiled code, so a process that touches many features grows: a fresh `using JDyn` is about 0.5 GB resident
(0.3 GB of it the file-backed package image), the first `dynare()` of a model adds 0.1-0.25 GB, each further model about 10 MB,
and the whole test suite in one process reached 3.5 GB. Two things are on by default and cost nothing measurable:
a dropped workspace (and its model and generated code) is garbage collected, and `dynare()` returns freed heap pages to the
operating system (`malloc_trim`, glibc) when it finishes.

For a long loop over many models:

```julia
JDyn.set_performance_mode!(:efficient)   # or JDYN_PERFORMANCE_MODE=efficient: also a full GC and cache release after every dynare()
JDyn.release!()                          # between batches: forget the current workspace and the solver caches, GC, trim
```

The test suite runs in a few child processes in turn (a child stops after the file that takes it above `JDYN_TEST_RECYCLE_MB`,
default 1500; `0` keeps one process), which bounds its peak at about 2.1 GB instead of 3.5 GB at the price of about 30% more
wall time. Numbers and the options that were measured and rejected are in `docs/MEMSAVE.md`.

## Build time and the development loop

JDyn is one package, so an edit under `src/` recompiles it. `JDYN_PRECOMPILE_WORKLOAD` (read when the image is built) chooses
how much is precompiled: `none` (about 20 s, first `dynare()` of a session about 2 minutes), `order1` (load, steady state,
order-1 solution, IRFs and simulation: about 150 s, but a first `estimation` then takes about 70 s), `estimation` (the default:
`order1` plus a posterior-mode estimation, about 270 s of precompile, first `estimation` about 10 s), `full` (also order 2).
Set it before installing or updating, e.g. `ENV["JDYN_PRECOMPILE_WORKLOAD"] = "order1"` for a quicker install if you don't estimate. For development use `none` plus the Revise runner, which keeps
one Julia session and picks edits up without recompiling; see "Development loop" in `docs/BUILD_PERF.md`.

## Licence

GPL v3 (see `LICENSE`). Parts are derived from Dynare 7.2 and from pydyn; see [NOTICE.md](NOTICE.md).

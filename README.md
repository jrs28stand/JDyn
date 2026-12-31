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

Also ported from Dynare's toolboxes: Markov-switching SBVARs (`ms_estimation`, `ms_irf` ..., `sbvar`; [docs/MS_SBVAR.md](docs/MS_SBVAR.md);
the `ms_*` commands run Dynare's C programs, downloaded when first needed on x86_64 Linux, elsewhere built once with `JDynCore/deps/msbvar/build.sh`), Bayesian VARs a la Sims ([docs/BVAR.md](docs/BVAR.md)), heterogeneous-agent models (`heterogeneity_dimension`, `heterogeneity_compute_steady_state`,
`heterogeneity_solve`, `heterogeneity_simulate`; [docs/HETEROGENEITY.md](docs/HETEROGENEITY.md)), global sensitivity analysis with the
`irf_calibration` / `moment_calibration` blocks ([docs/GSA.md](docs/GSA.md)), skewed shocks with the pruned skewed Kalman filter and smoother
(`skew` in `shocks` and `estimated_params`, `kalman_algo=5`; [docs/SKEWED_SHOCKS.md](docs/SKEWED_SHOCKS.md)) and `stoch_simul(partial_information)`
([docs/PARTIAL_INFORMATION.md](docs/PARTIAL_INFORMATION.md)), and the semi-structural tools: estimation of single equations and systems (`dyn_ols`, `sur`,
`pooled_ols`, `pooled_fgls`, `olsgibbs`, `surgibbs`), `cherrypick`, `aggregate`, `equation.evaluate` and `plot_contributions`
([docs/SEMI_STRUCTURAL.md](docs/SEMI_STRUCTURAL.md)), the balanced growth path tools (`bgp.write`; [docs/BGP.md](docs/BGP.md)) and the
report builder (`report`, LaTeX and PDF; [docs/REPORTING.md](docs/REPORTING.md)).

## How it works

1. The Dynare 7.2 preprocessor (C++) reads the `.mod` file and writes JSON (symbols, statements) plus Julia
   code for the residuals and derivatives of the model (`language=julia`, up to third order).
2. JDyn runs the statements in order. MATLAB lines in the `.mod` file (calibration code, loops,
   `set_param_value`, `M_.params(i) = ...`, helper functions, `_steadystate.m` files) go through a
   MATLAB-subset interpreter. Code it cannot follow is refused with an error when it could change the
   model, and skipped with a warning otherwise; it never silently gives a different calibration. Common Dynare functions work there
   (`simult_`, `irf`, `forecasts.run`, `sample_hp_filter`, `lyapunov_symm`, `<model>.epilogue_dynamic`, ...: docs/CAPABILITIES.md).
   Many of Dynare's own helper functions (`get_irf`, `set_parameters`, `disp_th_moments`, `dynare_resolve`, ...) run from Dynare's
   `.m` files shipped with JDyn, and a Dynare function that JDyn does not have is named as such. There,
   `options_` reads as it would in Dynare at that line, defaults included. What these lines print (`disp`, `display`, `fprintf`,
   `printf`, `warning`) appears while `dynare()` runs the file; `JDyn.console_output!(false)` turns it off. The value of a
   statement without a semicolon is not shown. `JDyn.load` only reads the model: lines that need results, plots or random
   numbers are left for `dynare()`, and it says so.
3. The numerical work (steady state, QZ-based first-order solution as Dynare's `dyn_first_order_solver`,
   Lyapunov-based moments) is in Julia. Orders 2 and 3 are in Julia too; order 4 and above use Dynare's own C++ k-order library (see below).

## Requirements

- Julia 1.11 or later (tested with 1.12). JDyn is four packages in this repository: `JDynCore` (all of the code), `JDynWarm` (compiled methods only), `JDynStart` (a few lines that
  keep Julia's garbage collector off while the others load) and `JDyn` (a thin wrapper that re-exports the code); the split needs `[sources]` in `Project.toml`, which Julia 1.10 does not read. See "Install" below.
- The Dynare 7.2 preprocessor, built from the Dynare 7.2 sources without Octave or MATLAB:

```sh
curl -fLO http://archive.ubuntu.com/ubuntu/pool/universe/d/dynare/dynare_7.2.orig.tar.xz
mkdir -p dynare-7.2 && tar -xf dynare_7.2.orig.tar.xz -C dynare-7.2 --strip-components=1
cd dynare-7.2/preprocessor && meson setup --buildtype=release ../../pp && meson compile -C ../../pp
export DYNARE_PREPROCESSOR=$PWD/../../pp/src/dynare-preprocessor
```

(build dependencies on Ubuntu: `g++ meson ninja-build flex libfl-dev bison libboost-dev`).

### Install

`using JDyn` is all a user writes; the code lives in `JDynCore/` and `JDyn` re-exports every name of it (exported or not: `JDyn.<internal>` works).
Installing compiles JDyn's functions once, so that the first `dynare()` call of a session does not have to: about 23 minutes on a slow
2-core machine, once per install or update. The work is spread over three packages that compile one after the other, each needing about
4 GB of memory (`JDynWarm` holds only compiled code; the fourth, `JDynStart`, is tiny). Pkg ignores `[sources]` of a package added by URL, so add all
four in one call:

```julia
using Pkg
ENV["JULIA_HEAP_SIZE_HINT"] = "1500M"   # recommended: limits the memory the install needs (see below)
url = "https://github.com/jrs28stand/JDyn"
Pkg.add([PackageSpec(url=url, subdir="JDynStart"), PackageSpec(url=url, subdir="JDynCore"),
         PackageSpec(url=url, subdir="JDynWarm"), PackageSpec(url=url)])
```

`JULIA_HEAP_SIZE_HINT` tells Julia's garbage collector how much memory to aim for; it is a target, not a hard cap, and changes no
results. The precompile processes inherit it from the session that installs; the 4 GB above were measured with it. Set it the same way before
`Pkg.update()` or any rebuild. Do not set it for sessions that run models: near the limit every garbage collection is a full one, and
files with large simulations run up to six times slower. An installation made before 24 December 2026 has two
or three packages: run the call above once more. For a quicker install and slower first calls, see `JDYN_PRECOMPILE_WORKLOAD` under
"Build time and the development loop".

From a clone, `julia --project=. -e 'using Pkg; Pkg.instantiate()'` is enough (`[sources]` points JDyn at the others). Adding only the JDyn URL fails
with "JDynStart has no known versions".

### Order 4 and above (optional): Dynare's k-order library

Orders 1 to 3 need no compiled library: the solution, simulations, moments, filters and estimation are in Julia. Three things use Dynare's own C++ library (`libkorder`, the code behind
`k_order_solver`), through a small C API in `JDynCore/deps/korder/` that is called with `ccall`: decision rules of order 4 and above, the welfare of Ramsey models at order 3 and above,
and the Octave mode, which reproduces Dynare's digits.

**On x86_64 Windows and Linux (glibc 2.38 or newer) nothing needs building:** JDyn downloads a prebuilt copy
with its own OpenBLAS the first time it is needed (installing JDyn does not need it; artifact `korder` in `JDynCore/Artifacts.toml`; tarballs on the repository's `binaries` branch).
Elsewhere, or to use your own build, build it once from the Dynare 7.2 source tree, without MATLAB or Octave:

```sh
JDynCore/deps/korder/build.sh /path/to/dynare-7.2           # Linux/macOS: needs g++ >= 13 (C++20, OpenMP), BLAS and LAPACK
JDynCore/deps/korder/build_windows.sh /path/to/dynare-7.2   # Windows (MSYS2 MINGW64 shell), or cross-compiled; see the script
```

JDyn looks for the library at the `library=` keyword of `k_order`, then the environment variable `JDYN_KORDER_LIB`,
then `JDynCore/deps/korder/`, then the downloaded copy, and raises a `KOrderError` with these instructions if none is found.
To publish a new prebuilt version: `tools/make_korder_artifacts.jl`.

### Dynare's bytecode solver (`model(bytecode)`, `model(block, bytecode)`)

Models with the `bytecode` option are simulated, and their steady states solved, by Dynare's own bytecode MEX file
(`mex/sources/bytecode`: block Newton, Markowitz sparse elimination, UMFPACK), compiled unchanged into
`JDynCore/deps/bytecode/libjdyn_bytecode.so` and called with `ccall` (`deps/bytecode/jdyn_bytecode_mex.cc` is the in-memory MEX
API it runs on). Build it once, without MATLAB or Octave (needs g++ >= 13, SuiteSparse's UMFPACK with `umfpack.h`
(`libsuitesparse-dev`), BLAS and LAPACK):

```sh
JDynCore/deps/bytecode/build.sh /path/to/dynare-7.2      # or JDYN_BYTECODE_LIB=/path/to/libjdyn_bytecode.so
```

The MEX file reads the preprocessor's `<name>/model/bytecode/{static,dynamic}.{cod,bin}` (and `block/`), which JDyn's preprocessor run
writes next to the JSON. Honoured: `stack_solve_algo` 0, 4, 5 (in the MEX file) and 1, 6 (`sim1_lbj.m`, or
`solve_block_decomposed_problem.m` with `block`, calling the MEX file's `evaluate`; `stack_solve_algo` 1 and 6 also run on the model's own
functions without the bytecode option), `solve_algo` 5 and 6 for the steady state (the other values through `dynare_solve` on the MEX
file's residual and Jacobian, per block with `block`), `markowitz`, `minimal_solving_periods`, `steady_markowitz`,
`steady_solve_algo`, extended path (order 0), `print_bytecode_static_model` and `print_bytecode_dynamic_model`; `dynatol.f` defaults to
Dynare's 1e-5. **Refused, never replaced by JDyn's own solvers** (`BytecodeError`): `stack_solve_algo` 2 and 3 and `solve_algo` 7 and 8
with the bytecode option (the MEX file calls MATLAB's `ilu`, `gmres`, `bicgstab`), a missing library, `varexo_det`. Dynare's own errors
are reproduced (`linear_approximation`, `endogenous_terminal_period`, controlled paths, `stack_solve_algo` 8 to 10 with bytecode;
`stack_solve_algo=7` fails inside the MEX file, a failed simulation). See `docs/BYTECODE_PROGRESS.md`.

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
expectation-errors variants), `[oo_.dr, oo_.occbin.simul] = occbin.solver(...)`, `irfs = occbin.irf(M_, oo_, options_)`, `discretionary_policy`,
`[dr, info, params] = resol(check_flag, M_, options_, dr_in, ys, xs, xds)` (Dynare 7.2's signature; solves at the current `M_.params`, returns the rules without storing them), `[info, oo_, options_, M_] = osr.run(M_, options_, oo_, var_list, params)` (the call the preprocessor writes; the legacy `i_var, W` form is refused), `oo_.conditional_forecast = conditional_forecasts.run(M_, options_, oo_, bayestopt_, estim_params_, constrained_paths, constrained_vars, options_cond_fcst)` (estimated parameters come from `oo_` and the file's `estimated_params`, not from the `bayestopt_`/`estim_params_` arguments; a numeric `parameter_set` is refused), `[oo_, ts] = perfect_foresight_solver(...)` (the second output is the simulation's dseries),
`occbin.posterior_importance_sampling`, `occbin.plot_irfs`, `occbin.plot_regimes`, `occbin.make_chart` (`docs/OCCBIN_PPF.md`, `docs/OCCBIN_ESTIMATION.md`), `cli.evaluate.posterior_kernel`,
`evaluate_likelihood`, `evaluate_posterior_kernel`, `evaluate_planner_objective`, the backward-model and extended-path functions and `send_*_to_workspace`. Options the
script sets in `options_` (e.g. `options_.mh_replic = 2000;`) are used. MATLAB code the interpreter cannot follow
stops with an error naming it.

**Options are honoured or refused, never ignored.** This holds for the options of Dynare statements and for fields of
`options_` that MATLAB lines of a `.mod` file set in a `dynare()` run. A field JDyn does not act on stops the run with a message
naming it when it could change results or saved files (e.g. `options_.cmaes.Resume = 1;`). Fields that only affect figures,
printing or speed, fields with no effect in Dynare and names nobody knows give a warning (the value is kept). Setting a field to
the value it already has, or copying `options_` as a whole, is not an error. The table is in `JDynCore/src/option_fields.jl`.
The estimation settings one by one: [docs/OPTIONS_ESTIMATION.md](docs/OPTIONS_ESTIMATION.md).

**Shock decomposition figures.** `plot_shock_decomposition` takes `type` (`qoq`, `yoy`, `aoa`), `realtime`, `vintage`, the plot dates, `diff`, `flip`,
`detail_plot`, `init2shocks`, the shock groups and `write_xls`, and the annual squeeze of a quarterly decomposition that `options_.plot_shock_decomp.q2a`
describes. As in Dynare, each `plot_shock_decomposition` starts from the defaults: a line `options_.plot_shock_decomp.type = ...` before it has no effect (JDyn
says so); use the statement's option. The spreadsheet is written with XLSX.jl, which is loaded when the first one is written. `shock_decomposition` draws its own figures too, unless
it says `nograph`. The axis has the dates of the data (Dynare forgets them after the first command).

**Decompositions of a forecast.** One line, which Dynare does not have, goes on after the sample: `options_.shock_decomp.forecast_periods = 8;` before `shock_decomposition`, or
`JDyn.shock_decomposition(model, data; forecast_periods=8)`. It needs no change of the data file. That, Dynare's `forecast_type` and Excel files with empty rows:
[docs/FORECAST_DECOMPOSITIONS.md](docs/FORECAST_DECOMPOSITIONS.md).

**Colours.** `options_.palette = 'okabe_ito';` (or `dynare(file; palette="okabe_ito")`) chooses the colours of the figures that tell shocks, groups or variables apart,
the statement's `colormap` those of one figure; `options_.palettes.<name>` holds lists of your own and `options_.palette_pins.<shock>` a fixed colour. A shock
has the same colour in every figure, and too few colours never stop a run. Without a choice the shock decomposition figures of a `.mod` file have Dynare's colours, as in
pydyn: [docs/PALETTES.md](docs/PALETTES.md).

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

### Method of moments and identification

`method_of_moments` runs Dynare's GMM, SMM and IRF matching, frequentist and Bayesian, with the `matched_moments`, `matched_irfs` and `matched_irfs_weights` blocks:
[docs/METHOD_OF_MOMENTS.md](docs/METHOD_OF_MOMENTS.md). From Julia: `method_of_moments!(ws; mom_method=:gmm, ...)`, `mom_report(ws)`, `matched_irfs_table(ws)`; the
`irf_matching_file` may be a Julia function. `identification` works at orders 1 to 3: [docs/IDENTIFICATION.md](docs/IDENTIFICATION.md).

### Several chains at once: `julia -t auto`

An estimation with `mh_nblocks` above 1 runs its chains side by side when Julia has several threads: start it with `julia -t auto` (or set
`JULIA_NUM_THREADS=auto`). The number of threads is fixed when Julia starts, so JDyn cannot do this by itself. Every chain has its own random numbers and the draws are the
same bit for bit as in one thread. The chains stay in one thread in Octave mode, with nonlinear filters, OccBin, discretionary policy and Ramsey models, with external functions,
prior restrictions, estimated initial states, `lyapunov=fixed_point`, and with a steady-state file or a `steady_state_model` that calls the user's own functions, because
an evaluation of the likelihood can leave something behind for the next one there. `JDYN_PARALLEL=0` switches it off.

### Data files and `data(...)`: where JDyn differs from Dynare

- **Spreadsheets (`.xlsx`).** JDyn reads the cells of an `.xlsx` file itself (`JDynCore/src/xlsx_cells.jl`: a zip archive of XML
  files, unpacked with zlib) and applies Dynare's `load_xls_file_data.m` with Octave's `xlsread` on top of them
  (`JDynCore/src/xlsx.jl`): numeric cells are read as the stored doubles, empty cells are NaN, and the first column holds the dates
  if it contains text, the first row the names (else `Variable_i`); `xls_sheet` (number or name) and `xls_range` (e.g. `a1:b54`)
  are honoured. Date- or time-typed cells, unknown sheets, bad ranges and unreadable files are refused with a message; boolean
  cells are ignored. A workbook the reader does not understand is opened with [XLSX.jl](https://github.com/felipenoris/XLSX.jl).
  The two agree on the 349 sheets of 161 workbooks (JDyn's, XLSX.jl's own tests, and files written by Excel, LibreOffice and
  openpyxl); `test/test_file_readers.jl` repeats the comparison. XLSX.jl is not used first because a package loaded during a run
  makes Julia discard thousands of JDyn's compiled methods: the run then takes up to a minute longer. The old binary `.xls`
  (BIFF) format is refused ("not supported"), as in pydyn and Octave's io package; save the file as `.xlsx`.
  `dseries('x.xlsx')` reads the first sheet whole, or what `options_.xls_sheet` and `options_.xls_range` name.
- **MAT-files.** JDyn reads levels 5 and 7 (MATLAB's default) itself and version 7.3 through the HDF5 library; files of version 4
  and files that hold MATLAB's own objects (string, datetime, table, classdef) are read by MAT.jl. The first file of that kind makes
  the run slower for the same reason as above. A function handle in a file is read as the struct that describes it and cannot be called.
- **`data(series=...)` together with the `datafile` option.** Dynare 7.2 silently uses the datafile and ignores the series.
  JDyn refuses this combination by default (an option is never silently ignored); in Octave mode (`JDYN_OCTAVE_EXACT=1`, the
  testing standard) it reproduces Dynare's behaviour, with a warning.

### Settings and fields carried from one statement to the next

- **`sub_draws`.** As in Dynare, the number of sub-draws that one estimation works out by default becomes `options_.sub_draws`, and a
  later estimation of the same file uses it.
- **`oo_.autocorr`** holds the lags of the run that wrote it. Dynare writes it cell by cell and keeps the cells of an earlier run with a
  larger `ar`.
- **`prior irfs`** leaves `options_.noprint` as it was; in Dynare it stays on.
- **Empty CSV cells** are missing observations (an empty line in a file of one column too); Dynare under Octave reads them as 0.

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

## Numerical methods: what runs where Dynare picks one

Where Dynare 7.2 chooses a numerical method (an option value, or an Octave routine it calls), JDyn runs the same method, or runs the same
algorithm in an approved equivalent implementation and says so once per run, or stops with an error. The list below is the part of
`docs/METHODS_AUDIT.md` a user is likely to meet. Warnings appear once per run.

**Equivalent implementations, announced by a warning**

| Where | JDyn runs | Dynare / Octave runs |
|---|---|---|
| `lik_init=4` | MatrixEquations.jl `ared` | SLICOT `SB02OD` (`kalman_steady_state.mex`): same Riccati equation, extended pencil and ordered generalised Schur form; the likelihood agrees to about 1e-12 |
| `simul.robust_lin_solve` Krylov steps | JDyn's own BiCGStab and GMRES loops, unpreconditioned, tolerance 1e-6, Octave's iteration caps | Octave's `bicgstab.m`, `gmres.m` |
| `stack_solve_algo=2/3`, `solve_algo=7/8`, `incomplete_lu` of type `ilutp` | UMFPACK LU with the entries of L and U below `droptol` dropped (type `nofill` is Octave's ILU(0), bit for bit; `crout` and `milu` are refused) | Octave's `ilu` |
| unseeded gamma, beta, inverse gamma and Weibull prior draws | the algorithms of Distributions.jl's samplers, bit for bit | Octave's `gamrnd`, `betarnd`, `wblrnd`, whose generator Dynare does not seed: Dynare's own runs are not reproducible either |
| `hp_filter` (`sample_hp_filter.m`) | dense LU | banded Cholesky (`dpbtrf`) |
| Gauss-Hermite nodes (stochastic extended path) | LAPACK MRRR for the tridiagonal Jacobi matrix | `eig` of the full matrix (`dsyev`) |

**Complex intermediate values in model code** (a negative base with a fractional exponent, the log or square root of a negative number).
Octave goes on in complex arithmetic; JDyn's ordinary evaluation is real (NaN, so a solver rejects the step), without a warning, as pydyn.
At Dynare's checkpoints, where the complex values decide an error code and the penalty an optimiser sees, JDyn evaluates the model's
generated MATLAB code again with Octave 8.4's scalar semantics (xpow, GCC's complex product and quotient, glibc's clog/cexp/csqrt/cabs,
narrowing of a zero imaginary part), in the default mode and in Octave mode: the steady_state_model block and the static residuals of its
steady state (evaluate_steady_state_file.m / evaluate_steady_state.m: info 19 with the residuals' sum of squares, 21 with the squared
imaginary parts, 22, 23, 24) and the dynamic Jacobian (stochastic_solvers.m: 6 with the squared imaginary parts, 10, 8). The steady-state
search, perfect foresight and a `_steadystate.m` file stay real; a block function (`model(block)`) that computes a complex number is
refused. In the default mode the MATLAB output is made by a second run of the preprocessor the first time a checkpoint needs it. A model
whose steady state itself needs such values (`log(y) - log(p)` with both negative, where Dynare's imaginary parts cancel) therefore cannot be
used: rewrite the equation, here as `log(y/p)`.

**Same library family, separate build.** The inverse FFT of the filtered theoretical moments uses FFTW.jl (planner `ESTIMATE`, scaled as
liboctave's `ifft`). Octave calls the system's libfftw3, FFTW.jl its own build of the same library: the two choose different codelets for
some sizes and differ in the last bit (measured: at most 2 eps of the largest element). No warning is given.

**Documented, no warning.** The default path (when `octave_exact` is off) uses Julia's UMFPACK settings, OpenBLAS, the smoother's own ordering of
states, SpecialFunctions' `erfcinv` in forecast intervals and Julia's random generators; results agree with Dynare's to rounding. The
octave-exact mode (`JDyn.set_octave_exact!(true)`, used by the acceptance tests) runs Octave's own ports of these (the reference BLAS and
LAPACK, glibc's `libm`, Octave's Mersenne twisters). The elementary functions of the interpreter, of compiled residuals and derivatives and
of `steady_state_model` call glibc's `libm` through `ccall` in both modes (Julia's own functions where it cannot be loaded; a warning says so).

`optim('UseParallel', true)` is read by fmincon only (`mode_compute=1`, `osr` `opt_algo=1`), where the finite-difference points are
evaluated in parallel. For every other optimiser it is a no-op, as in Dynare (Octave's other optimisers do not read it). The parallel evaluation uses Julia threads: start Julia with several (`julia -t auto`, or `JULIA_NUM_THREADS`); with one thread `UseParallel` runs the same points one after the other, with the same result.

`analytic_derivation` with a steady-state function that changes parameters is refused: Dynare switches to `analytic_derivation_mode=-2`
there, which is not ported.

## Dynare 7.2 bugs

Where Dynare 7.2 has what looks like a bug, JDyn gives the corrected result by default, and `replicate_dynare_bugs=true`(a keyword of `dynare()`, `smooth` and the functions below, or `options_.replicate_dynare_bugs = true` in the `.mod` file) reproduces Dynare's outputinstead. A run that reaches one of these places logs one warning per bug (`@warn`, `_group = :dynare_bug`, `_id = :dynare-bug-<id>`)that names it, says what JDyn does and how to get the other behaviour. The ids are the ones pydyn uses for the same bugs (`planner-objective-order2-wyu-kron` is JDyn's own: pydyn does not have that bug).

<a id="dynare-bug-osr-discount-factor-blocks-order-3"></a>
### `osr-discount-factor-blocks-order-3`: osr in the file: every earlier command at order 3 stops

- **Dynare 7.2** (mex/sources/k_order_perturbation/k_order_perturbation.cc, stochastic_solver/k_order_pert.m): with osr_params or a planner objective in the file the preprocessor declares the parameter `optimal_policy_discount_factor`, which has no value until the policy command runs; k_order_perturbation refuses parameters that are NaN, so `stoch_simul(order=3)` (or k_order_solver) before osr stops with "k_order_pert was unable to compute the solution", although no equation reads the parameter.
- **JDyn by default**: solves; only this one parameter may be without a value.
- **Evidence**: test/test_command_sequences.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-resampling-systematic-ignored"></a>
### `resampling-systematic-ignored`: estimation(resampling=...) after another choice of resampling

- **Dynare 7.2** (preprocessor/src/DynareBison.yy (o_resampling), nonlinear-filters/sequential_importance_particle_filter.m): the preprocessor writes nothing for `resampling=systematic`, and for `none` and `generic` only that flag and `systematic = false`: after an estimation with another choice, or a line that switched one on, the old flag stays on. `resampling=systematic` after `none` runs without resampling; with `generic` and `none` both on the sis filter resamples below the threshold and otherwise moves the particles.
- **JDyn by default**: the option of the statement switches its own flag on and the two others off.
- **Evidence**: test/test_command_sequences.jl (both settings; replicated likelihoods equal Octave's).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-change-type-parameter-value"></a>
### `change-type-parameter-value`: A value given to a symbol that `change_type` has moved out of the parameters overwrites a parameter

- **Dynare 7.2** (preprocessor/src/NumericalInitialization.cc (InitParamStatement::writeOutput)): for `parameters r t q; t = 0.4; change_type(var) t;` the driver writes `M_.params(k) = 0.4` with k the number of t among the variables of its new type, so another parameter (q) silently takes the value.
- **JDyn by default**: the value is that of a workspace variable only.
- **Evidence**: test/test_rulings4.jl (both settings; replicated M_.params and rules equal Octave's).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ivf-shock-mapping-names"></a>
### `ivf-shock-mapping-names`: OccBin inversion filter: smoothed shocks stored under each other's names

- **Dynare 7.2** (+occbin/IVF_posterior.m, line 124): IVF_posterior.m stores the filtered shocks, which are in the order of IVF_shock_observable_mapping, in the rows of the shocks with a non-zero variance in declaration order: with `[3 2]` the smoothed series of the two shocks are swapped.
- **JDyn by default**: each series is stored under its own shock.
- **Evidence**: test/test_rulings4.jl (both settings; replicated oo_.SmoothedShocks equal Octave's).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ep-lmmcp-equation-order"></a>
### `ep-lmmcp-equation-order`: Stochastic extended path, full tree, ep.solve_algo=10: LMMCP pairs the bounds with the wrong equations

- **Dynare 7.2** (ep/ep_problem_0.m, ep/solve_stochastic_perfect_foresight_model_0.m): ep_problem_0.m leaves the equations in the order of the model block instead of M_.dynamic_mcp_equations_reordering (which ep_problem_1.m applies), so the lower and upper bounds of a variable act on another equation.
- **JDyn by default**: each bound acts on its own equation.
- **Evidence**: test/test_rulings4.jl (both settings; replicated path equals Octave's).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-lin-solve-zero-step"></a>
### `lin-solve-zero-step`: Perfect foresight with a tight dynatol.f: lin_solve.m returns a zero Newton step

- **Dynare 7.2** (perfect-foresight-models/lin_solve.m, sim1.m (lin_solve_robust), sim1_linear.m): lin_solve.m returns x = 0 whenever norm(b) < sqrt(eps) = 1.5e-8: with dynatol.f below that, the iterations stand still at a residual that has not converged and the simulation fails. The same test is used with stack_solve_algo 2 and 3, robust_lin_solve and model(block); in a linear model (sim1_linear.m) with tiny shocks the simulation reports success with the initial guess unchanged.
- **JDyn by default**: solves the system until the residual meets dynatol.f (a linear model: solves it).
- **Evidence**: test/test_rulings4.jl, test/test_zero_step.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-xls-options-ignored"></a>
### `xls-options-ignored`: data(xls_sheet=, xls_range=) is ignored

- **Dynare 7.2** (dseries/src/read/load_data.m, utilities/dataset/makedataset.m): the `data` command stores the two options in options_.dataset, but the file is read by dseries, whose load_data.m takes options_.xls_sheet and options_.xls_range: the first sheet is read.
- **JDyn by default**: reads the sheet and range given.
- **Evidence**: test/test_rulings4.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-smoother-multivariate-diffuse"></a>
### `smoother-multivariate-diffuse`: Multivariate diffuse smoother drops terms of the backward recursion

- **Dynare 7.2** (missing_DiffuseKalmanSmootherH1_Z.m): missing_DiffuseKalmanSmootherH1_Z.m (kalman_algo=3), in a diffuse period without observations or with F_inf = 0: it leaves the forecast aK and the updated state at zero, takes Lstar = 0 where F_star is zero, flips the sign of Lstar' r0 in the backward recursion and uses T' twice in N2.
- **JDyn by default**: the textbook recursion (equal to Dynare's own univariate smoother, kalman_algo=4).
- **Evidence**: test/test_smoother.jl (smo_* and sd_* cases in both modes: corrected equals Dynare's univariate output, replicated equals Dynare's multivariate output).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-smoother-univariate-uncertainty"></a>
### `smoother-univariate-uncertainty`: Univariate diffuse smoother: wrong smoothed state uncertainty

- **Dynare 7.2** (missing_DiffuseKalmanSmootherH3_Z.m (DsgeSmoother.m with smoothed_state_uncertainty)): missing_DiffuseKalmanSmootherH3_Z.m keeps N_1 fixed in an F_inf = 0 observation, so `smoothed_state_uncertainty` (oo_.SmoothedVariables state uncertainty, V) is wrong in the diffuse phase.
- **JDyn by default**: updates N_1 with L_i as the recursion requires.
- **Evidence**: test/test_smoother.jl (state-uncertainty cases, both modes).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-filter-initial-state"></a>
### `filter-initial-state`: filter_initial_state: period-0 state centred on T a (and T applied twice with the diffuse filter)

- **Dynare 7.2** (DsgeSmoother.m, missing_DiffuseKalmanSmootherH1_Z.m): DsgeSmoother.m hands the smoother T*a0 as the initial state, so the smoothed period-0 state is centred on T a instead of the prescribed a; missing_DiffuseKalmanSmootherH1_Z.m then applies T a second time (the first forecast is T T a).
- **JDyn by default**: centres the period-0 state on the prescribed a and uses T a as the first forecast.
- **Evidence**: test/test_smoother.jl (filter_initial_state cases, both modes); test/test_dynare_bugs.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-forecast-hpd-bands-trend"></a>
### `forecast-hpd-bands-trend`: forecast after estimation: HPD bands lack the trend / data mean

- **Dynare 7.2** (+forecasts/run.m): with `prefilter` or an `observation_trends` block, forecasts.run adds the data mean / trend to the mean forecast of the observed variables but not to HPDinf / HPDsup, so the interval is centred on the steady state, not on the forecast.
- **JDyn by default**: shifts the interval with the mean forecast (Jacob's ruling, 3 Dec 2026: a bug in both ports).
- **Evidence**: test/test_forecast.jl (est_nk and est_ur variants, replicated bands equal Dynare's).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-forecast-prefilter-var-list"></a>
### `forecast-prefilter-var-list`: forecast with prefilter: steady state taken at a position in var_list

- **Dynare 7.2** (+forecasts/run.m): with `prefilter` the forecast subtracts oo_.dr.ys(i_var_obs), indexing the steady state of the observed variable by its position in var_list; that is wrong unless var_list lists the observed variables in declaration order, and the forecast fails when an observed variable is missing from var_list.
- **JDyn by default**: uses the observed variable's own steady state and does not require the observed variables in var_list.
- **Evidence**: test/test_forecast.jl (var_list permutations; the failure is an ArgumentError under replicate_dynare_bugs=true).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-epilogue-six-decimal-rounding"></a>
### `epilogue-six-decimal-rounding`: epilogue block: results rounded to 6 decimals

- **Dynare 7.2** (epilogue_dynamic.m (generated by the preprocessor), dseries): the dseries `from ... to ... do` loop of epilogue_dynamic.m writes every assigned series back through sprintf('%f'), i.e. rounded to 6 decimals.
- **JDyn by default**: keeps the full double precision.
- **Evidence**: test/test_parity_epilogue.jl (replicated series equal Dynare's, corrected ones agree to 1e-6); test/test_dynare_bugs.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-planner-objective-order2-wyu-kron"></a>
### `planner-objective-order2-wyu-kron`: evaluate_planner_objective at order 2: Wyu uses kron(u, y) where kron(y, u) is meant

- **Dynare 7.2** (evaluate_planner_objective.m): builds Wyu from Uyy*kron(gu,gy) and Wyy*kron(Gu,Gy), which multiply kron(u, yhat), but evaluates Wyu*kron(yhat, u) (the layout of ghxu); with one shock or one predetermined variable the two agree, with several of both the conditional welfare mixes up the cross terms.
- **JDyn by default**: uses kron(gy, gu) and kron(Gy, Gu), the layout of the evaluation.
- **Evidence**: test/test_optimal_policy.jl (welf(bugs)); test/test_dynare_bugs.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-planner-objective-det-shocks-empty-exo-simul"></a>
### `planner-objective-det-shocks-empty-exo-simul`: evaluate_planner_objective / osr with a planner_objective: deterministic shocks before any simulation stop on oo_.exo_simul(1,:)

- **Dynare 7.2** (evaluate_planner_objective.m (get_initial_state), osr.objective.m): get_initial_state (evaluate_planner_objective.m) tests `all(oo_.exo_simul(1,:)==0)` before it reads M_.det_shocks; oo_.exo_simul is 0x0 until a stoch_simul (or a perfect-foresight setup) has run, so a `shocks` block with deterministic shocks followed by `osr` (or evaluate_planner_objective) without an earlier stoch_simul stops in Octave with "oo_(1,_): out of bound 0 (dimensions are 0x0)" (index out of bound in MATLAB).
- **JDyn by default**: uses the deterministic shocks of period 1 as the initial shock vector, as the code after the failing test intends; replicate_dynare_bugs stops with Dynare's message.
- **Evidence**: test/test_o1.jl (both modes); Octave 8.4 message checked on an empty oo_.exo_simul.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-slice-init-state-missing-ys0"></a>
### `slice-init-state-missing-ys0`: slice sampler with estimated initial states: set_init_state called without ys0 after 30 evaluations of the left end

- **Dynare 7.2** (estimation/slice_sampler.m, estimation/set_init_state.m): slice_sampler.m (the `neval(it)>30` branch, lines 245 and 256: `L=XLB` and the `while (isinf(fxl)||isnan(fxl))` loop after it) calls set_init_state(theta0,varargin{3:end}) without ys0, so the arguments shift (options_ is read as ys0, M_ as options_, ...) and Octave 8.4 stops in set_all_parameters.m line 39 with "structure has no member 'nvx'"; every other call in the file passes ys0.
- **JDyn by default**: passes ys0, as the other calls do; replicate_dynare_bugs=true stops with Dynare's message.
- **Evidence**: Octave 8.4 run of estimation/slice/fs2000_estimate_initial_states with the threshold lowered to neval(it)>1 (the message above, set_init_state.m line 55); test/test_r3b.jl (both modes). Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-slice-prior-draws-rejection-theta"></a>
### `slice-prior-draws-rejection-theta`: slice sampler, use_prior_draws with fast_likelihood_evaluation_for_rejection: the current point is evaluated instead of the prior draw

- **Dynare 7.2** (estimation/slice_sampler.m): slice_sampler.m (line 146, the use_prior_draws loop) evaluates `rejection_objective_function(objective_function,theta,Z1-rejection_penalty,...)` with the current point `theta`, while the branch without the fast rejection evaluates the prior draw `candidate`; the draw is then kept (best_candidate = candidate) on the strength of the current point's posterior.
- **JDyn by default**: evaluates the candidate, as the branch without the fast rejection does; replicate_dynare_bugs=true evaluates the current point as Dynare does.
- **Evidence**: test/test_eis.jl (both modes).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-draw-init-state-loglinear-rw-center"></a>
### `draw-init-state-loglinear-rw-center`: draw_init_state_from_smoother under loglinear: after an accepted draw the proposal is centred on a level deviation

- **Dynare 7.2** (estimation/draw_init_state_from_smoother.m): draw_init_state_from_smoother.m (line 314, after an accepted draw) sets alphahat0 = store_endo_initial_state.values - dr.ys with no loglinear branch, while lines 216-220 (and update_parameters_filter_initial_state) treat alphahat0 as a log deviation under loglinear; the next random-walk proposals are then centred on exp(level deviation) times the steady state.
- **JDyn by default**: uses log(values) - log(dr.ys) under loglinear, as lines 216-220 do; replicate_dynare_bugs=true uses Dynare's level deviation.
- **Evidence**: test/test_eis.jl (both modes).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mode-hessian-init-states"></a>
### `mode-hessian-init-states`: the Hessian at the mode leaves out the estimated initial states

- **Dynare 7.2** (estimation/dynare_estimation_1.m): dynare_estimation_1.m (line 288) reshapes the numerical Hessian at the mode with nx = nvx+nvn+ncx+ncn+nsx+np (line 153), which does not count the estimated initial states (estim_params_.nendoinit), so with estimate_initial_states_endogenous_prior any mode_compute > 0 with cova_compute stops with "reshape: can't reshape 1xN^2 array to nx x nx array".
- **JDyn by default**: computes the Hessian over all estimated parameters, initial states included; replicate_dynare_bugs=true stops with Dynare's message.
- **Evidence**: Octave 8.4 run of fs2000_estimate_initial_states with mode_compute=4 and slice_initialize_with_mode (reshape: can't reshape 1x169 array to 9x9 array); test/test_eis.jl (both modes).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-numgrad5-unrestored-x"></a>
### `numgrad5-unrestored-x`: numgrad5_ (csminwel gradient_method 15): x(i) is not restored after each coordinate

- **Dynare 7.2** (optimization/numgrad5_.m (csminwel1.m with NumgradAlgorithm 15)): numgrad5_.m leaves x(i) at xi - 2h at the end of coordinate i's loop (numgrad5.m ends it with `x(i) = xiold`, line 57), so the components after i are differentiated at a point shifted by -2h in every earlier coordinate.
- **JDyn by default**: restores x(i), as numgrad5.m does; replicate_dynare_bugs=true reproduces Dynare's shifted points.
- **Evidence**: test/test_r3b.jl (both modes, against numgrad5.m's restoring loop and Dynare's shifted one). Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-lik-init-5-pstar-nunit"></a>
### `lik-init-5-pstar-nunit`: lik_init=5: the likelihood's initial covariance is built as Harvey*eye(nunit), the smoother's as Harvey*eye(np)

- **Dynare 7.2** (dsge_likelihood.m (lik_init=5), DsgeSmoother.m): dsge_likelihood.m (case 5) builds Pstar = Harvey_scale_factor*eye(nunit) (nunit = the number of unit roots) and then assigns the stable block with a growing indexed assignment, so the result is not np x np unless the indices happen to fill it (Octave: nonconformant product in the Kalman filter) and the unit-root states beyond nunit lack the Harvey diagonal; DsgeSmoother.m uses eye(np).
- **JDyn by default**: uses Harvey_scale_factor*eye(np) in the likelihood as well, as the smoother does; replicate_dynare_bugs=true reproduces Dynare (the error when the result is not np x np, the missing diagonal where sizes conform).
- **Evidence**: test/test_r3b.jl (both modes). Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-korder-welfare-index-order"></a>
### `korder-welfare-index-order`: k_order_welfare: objective_m.cc asserts that the mapped derivative index is sorted

- **Dynare 7.2** (mex/sources/k_order_welfare/objective_m.cc (k_order_welfare.cc)): objective_m.cc (the C++ MEX behind k_order_welfare, used by evaluate_planner_objective at order > 2) asserts that the index of every planner-objective derivative, mapped to the decision-rule order, is sorted; with several variables in the objective whose decision-rule order differs from their declaration order the assertion fails and Octave aborts.
- **JDyn by default**: sorts the (symmetric) index and goes on.
- **Evidence**: test/test_r2.jl (neo_growth_ramsey_k_order does not reach the assertion); test/test_dynare_bugs.jl (registry).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mh-posterior-mean-variance"></a>
### `mh-posterior-mean-variance`: GetPosteriorMeanVariance: a one-draw file corrupts the posterior mean

- **Dynare 7.2** (GetPosteriorMeanVariance.m): when the kept part of a draws file is a single draw, GetPosteriorMeanVariance.m adds sum(x2)' (a scalar, the sum over the parameters) to every element of oo_.posterior.metropolis.mean; when that file is the first one kept (e.g. mh_replic=2), the mean, which starts as the scalar 0, stays a scalar.
- **JDyn by default**: adds the vector of draws.
- **Evidence**: test/test_ports1.jl (the replicated mean is the running sum of sum(x2)').
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mh-posterior-variance-parts"></a>
### `mh-posterior-variance-parts`: GetPosteriorMeanVariance: the posterior variance is too small with several chains

- **Dynare 7.2** (GetPosteriorMeanVariance.m, line 95): GetPosteriorMeanVariance.m adds up the chains and their files one after another and takes each file's draws around the mean so far, without the term for the change in the mean, so that oo_.posterior.metropolis.Variance is too small whenever there is more than one chain or file: by a few percent when the chains mix slowly.
- **JDyn by default**: gives the variance around the mean of all kept draws (divided by their number, as Dynare).
- **Evidence**: test/test_bugs4_est.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mh-recover-function-evals"></a>
### `mh-recover-function-evals`: mh_recover: acceptance ratio stored as FunctionEvalPerIteration

- **Dynare 7.2** (posterior_sampler_initialization.m): posterior_sampler_initialization.m stores the acceptance ratio of a chain found complete in record.FunctionEvalPerIteration.
- **JDyn by default**: stores the function evaluations per iteration.
- **Evidence**: Dynare 7.2 source (posterior_sampler_initialization.m); no JDyn test records both values yet.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mh-recover-several-saved-files"></a>
### `mh-recover-several-saved-files`: mh_recover: goes on in the wrong file when several files of a chain were saved

- **Dynare 7.2** (posterior_sampler_initialization.m): posterior_sampler_initialization.m (l. 540 and 553) moves NewFile on only when the number of files saved equals it. When the crashed run had saved two or more files of a chain, the recovered draws overwrite the first of them with other draws, the last files are never written and the estimation stops because files are missing; repeating mh_recover cannot finish.
- **JDyn by default**: goes on after the last file saved, so the recovered files are those of an uninterrupted run.
- **Evidence**: test/test_bugs3.jl (pydyn's cases): every file equals the uninterrupted chain's; replicated files equal Octave's; Jacob's ruling, 22 Dec 2026 (pydyn has the same id).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pac-evaluate-growth-sign"></a>
### `pac-evaluate-growth-sign`: PAC evaluate.m: sign of negative growth coefficients

- **Dynare 7.2** (print_expectations.m): print_expectations.m (l. 400-414, 461-475) prints a negative coefficient of a growth term with its sign and then subtracts it (0.5*x--0.3*y), and drops the sign of a first coefficient of -1, in the +<model>/+pac_expectations/+<name>/evaluate.m it generates. The model's solution is not affected.
- **JDyn by default**: each term has its own sign.
- **Evidence**: test/test_bugs3.jl (the generated text, both modes, against Dynare 7.2 under Octave; corrected: the value of the growth expression); Jacob's ruling, 22 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pac-evaluate-growth-lag"></a>
### `pac-evaluate-growth-lag`: PAC evaluate.m: lag of growth variables that have an auxiliary variable

- **Dynare 7.2** (rewrite_aux_variable.m, print_expectations.m): print_expectations.m, through rewrite_aux_variable.m (l. 29), shifts a lagged growth variable that has an auxiliary variable by orig_lead_lag - 1 and ignores the lag stored with the term: x1(-1) becomes x1.lag(2) in the generated evaluate.m. The model's solution is not affected.
- **JDyn by default**: the lag of the growth term.
- **Evidence**: test/test_bugs3.jl (as pac-evaluate-growth-sign); Jacob's ruling, 22 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mh-posterior-draws-index"></a>
### `mh-posterior-draws-index`: select_posterior_draws: pdraws(i,1) where pdraws(linee,1) is meant

- **Dynare 7.2** (estimation/posterior_analysis.m (select_posterior_draws)): with more than one _posterior_draws<k>.mat file Dynare writes pdraws(i,1) (the draw's number in the whole sample) where it means pdraws(linee,1) (its row in the file), which grows the cell array of every file after the first and leaves its first rows empty; with the decision rules saved, set_parameters_locally(M_, pdraws{linee,1}) then reads an empty cell and Dynare stops (xparam1(1): out of bound 0).
- **JDyn by default**: writes every draw in its row; replicate_dynare_bugs=true reproduces the layout and, with the decision rules, the stop.
- **Evidence**: pydyn tests/test_mh_files.py (Octave run, tests/data/mh_files/octave_small); test/test_ports2.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-prior-irfs-auxiliary-variables"></a>
### `prior-irfs-auxiliary-variables`: prior irfs(distribution) crashes with auxiliary variables (responses stored in arrays of the original variables)

- **Dynare 7.2** (cli/prior.m (irfs(distribution))): cli/prior.m preallocates ImpulseResponseFunctions.<shock> as NaN(M_.orig_endo_nbr, options_.irf, options_.prior_mc) and assigns the responses of all M_.endo_nbr variables to a slice of it: with auxiliary variables (leads or lags of more than one period, lagged exogenous variables) Octave stops with `=: nonconformant arguments (op1 is 4x8, op2 is 5x8)`.
- **JDyn by default**: stores the responses of the original endogenous variables (the first M_.orig_endo_nbr rows).
- **Evidence**: Octave 8.4 run of a model with e(-1) (op1 is 4x8, op2 is 5x8); test/test_ports2.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-prior-order-not-restored"></a>
### `prior-order-not-restored`: prior moments: options_.order stays 1 when the model cannot be solved at the prior mode

- **Dynare 7.2** (cli/prior.m): cli/prior.m sets options_.order = 1 for the duration of the command and restores it at the end, but `prior moments` returns early (`return` after printing `Cannot solve the model on the prior mode`) and skips the restoration: the .mod file's later statements see options_.order = 1 instead of its value (Dynare's default is 2).
- **JDyn by default**: restores options_.order before returning.
- **Evidence**: Octave 8.4 run (pfail: compute_moments_varendo after a failed `prior moments` runs at order 1 instead of stopping at `theoretical moments at order>1 require pruning`); test/test_ports2.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-prior-moments-failed-draws"></a>
### `prior-moments-failed-draws`: compute_moments_varendo('prior'): stops at the first prior draw that does not solve the model

- **Dynare 7.2** (estimation/prior_analysis.m, dsge_simulated_theoretical_covariance.m): prior_analysis builds the draws with prior_sampler(drsave) and dsge_simulated_theoretical_covariance reads `dr = pdraws{linee,2}` for every draw: the decision rule of a draw that did not solve is empty (or, when the first draw failed, the INFO code is read in its place), and th_autocovariances stops with `matrix cannot be indexed with .` (`scalar cannot be indexed with .` when the first draw failed). Any prior that lets some draws fail (indeterminacy, no steady state) makes the command unusable.
- **JDyn by default**: computes the moments over the draws that solve the model.
- **Evidence**: Octave 8.4 runs of a model whose prior allows indeterminacy (both messages); test/test_ports2.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-prior-moments-no-saved-dr"></a>
### `prior-moments-no-saved-dr`: compute_moments_varendo('prior'): stops when the decision rules of the prior draws were not saved

- **Dynare 7.2** (estimation/prior_analysis.m, dsge_simulated_theoretical_covariance.m): prior_analysis saves the decision rules only when size_of_the_reduced_form_model(oo_.dr) * options_.prior_mc <= options_.MaximumNumberOfMegaBytes (111 by default, so only for small models or small prior_mc); otherwise pdraws is a numeric matrix and dsge_simulated_theoretical_covariance's `pdraws{linee,1}` stops with `matrix cannot be indexed with {`, whether or not any draw failed.
- **JDyn by default**: recomputes the decision rule of each draw that solves and computes the moments.
- **Evidence**: Octave 8.4 run with options_.MaximumNumberOfMegaBytes = 1e-5; test/test_ports2.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-simpsa-contraction"></a>
### `simpsa-contraction`: simpsa: multiple contraction recomputes the costs of vertices 2:NDIM only

- **Dynare 7.2** (simpsa.m): after a multiple contraction simpsa.m loops `for k=2:NDIM`, so the last vertex (NDIM+1) keeps the cost of its old position.
- **JDyn by default**: recomputes the costs of all vertices 2:NDIM+1.
- **Evidence**: test/test_refusals2.jl (simpsa, replicate_dynare_bugs).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-posterior-smoother-auxiliary-loglinear"></a>
### `posterior-smoother-auxiliary-loglinear`: posterior smoother statistics under loglinear: -Inf for auxiliary variables of lagged exogenous variables

- **Dynare 7.2** (prior_posterior_statistics_core.m, store_smoother_results.m): prior_posterior_statistics_core.m adds log(SteadyState) to every variable under loglinear, also to the auxiliary variables of lagged and led exogenous variables, whose steady state is 0 and which store_smoother_results.m leaves in levels: their draws are -Inf.
- **JDyn by default**: gives the smoothed shock, as the frequentist smoother does.
- **Evidence**: test/test_parity2_results.jl (auxiliary variable of a lagged exogenous variable).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-check-ahead-periods"></a>
### `occbin-check-ahead-periods`: OccBin: simul_check_ahead_periods above simul_max_check_ahead_periods

- **Dynare 7.2** (+occbin/solver.m): occbin.solver prints a message that uses an undefined variable (`simul`) and fails.
- **JDyn by default**: lowers check_ahead_periods to the maximum, as the message says.
- **Evidence**: test/test_occbin_options.jl (OccbinDynareBug under replicate_dynare_bugs=true).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-irf-exo-pos"></a>
### `occbin-irf-exo-pos`: OccBin: occbin.irf with shocks(surprise) covering fewer shocks than the model has

- **Dynare 7.2** (+occbin/irf.m, +occbin/setup.m): occbin_setup leaves exo_pos at the shocked variables while irf passes one column per shock, and Dynare fails (the reference run stores that failure).
- **JDyn by default**: computes the responses for all shocks.
- **Evidence**: test/test_occbin_options.jl (OccbinDynareBug under replicate_dynare_bugs=true).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-write-regimes-rows"></a>
### `occbin-write-regimes-rows`: OccBin: occbin_write_regimes(periods=...) labels the rows with the periods but fills them with the first regimes

- **Dynare 7.2** (+occbin/write_regimes_to_xls.m): write_regimes_to_xls.m indexes regime_history(tp) with the row number instead of the period.
- **JDyn by default**: writes the regimes of the labelled periods.
- **Evidence**: test/test_occbin_estimation.jl (the rows of the regime table); test/test_dynare_bugs.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-inversion-filter-rng"></a>
### `occbin-inversion-filter-rng`: OccBin inversion filter: csolve's random search draws from the global random stream

- **Dynare 7.2** (optimization/csolve.m (called by the OccBin inversion filter)): the random search of csolve (when Newton makes no progress) draws from the global stream, so whether a likelihood evaluation succeeds depends on how far the stream has advanced: the same parameter vector can give a likelihood on one call and code 304 on the next.
- **JDyn by default**: each evaluation draws from a fresh generator seeded with the model's seed, so the likelihood is a function of the parameters.
- **Evidence**: test/test_occbin_estimation.jl (each evaluation draws from its own generator).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-backward-initial-guess-redraw"></a>
### `backward-initial-guess-redraw`: dynare_solve: the repair of a non-evaluable initial guess redraws the non-zero entries

- **Dynare 7.2** (dynare_solve.m): with solve_randomize_initial_guess (true by default) dynare_solve redraws find(x), the NON-ZERO entries (NaN included), although both its comments say the variables at their default value (0): that overwrites the user's starting values and keeps the zeros that usually cause the failure (almost certainly find(x) for find(~x)). It reaches every dynare_solve call: steady states (also the block solves), the Ramsey steady state and the backward-model period solves.
- **JDyn by default**: redraws the entries at the default value 0, as Dynare's comments intend, together with any non-finite entries (a JDyn addition: a NaN or Inf entry could otherwise never be repaired); all entries if there are none.
- **Evidence**: test/test_dynare_bugs.jl (index choice); test/test_gaps_backward.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-korder-varexo-det"></a>
### `korder-varexo-det`: k_order_perturbation with varexo_det

- **Dynare 7.2** (k_order_pert.m, k_order_perturbation.mex (via dynamic.m)): order 3 and above, or k_order_solver: the MEX file evaluates the dynamic model with the exo_nbr stochastic exogenous values only, so the M-file stops at the first deterministic exogenous variable ("x(2): out of bound 1"), which k_order_pert.m turns into info 9: stoch_simul then computes nothing (silently with noprint).
- **JDyn by default**: solves the model with the deterministic exogenous variables at their steady state (the decision rule of the stochastic part; the simulations at these orders ignore varexo_det anyway); replicate_dynare_bugs=true stops with the error.
- **Evidence**: pydyn tests/test_varexo_det.py (its Octave run: info 9); test/test_ports2.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pac-mce-parameters-equations"></a>
### `pac-mce-parameters-equations`: pac.mce.parameters: undefined variable `equations` with a parameter-valued bgp flag in optim_additive

- **Dynare 7.2** (+pac/+mce/parameters.m): the optim_additive loop reads M_.params(...)*equations.(eqtag).optim_additive.scaling_factor(i), a variable that does not exist in the function (the other loops read pacmodel.<part>.scaling_factor): Octave stops with "'equations' undefined".
- **JDyn by default**: reads pacmodel.optim_additive.scaling_factor(i), as the sibling loops do; replicate_dynare_bugs=true stops with Dynare's error.
- **Evidence**: test/test_ports2.jl; the intent is the sibling loops of the same file (no Octave run can give the corrected value).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-homotopy-terminal-steady-state"></a>
### `homotopy-terminal-steady-state`: perfect foresight with homotopy: a terminal steady state accepted at the solver's residual tolerance

- **Dynare 7.2** (perfect_foresight_solver.m, simul_perfect_foresight / homotopy_setup (via steady)): the steady state at the terminal exogenous values is solved only to the residual tolerance (options_.simul.steady_tolf, 1e-6 by default), and on a badly scaled model that can leave it visibly away from the exact one (RBC capital 34.67079 against 34.67196); every homotopy step then starts from it.
- **JDyn by default**: reproduces Dynare: the homotopy iterates (and the number of iterations) must match Dynare's, and no other terminal steady state is defined; a tighter `steady_tolf` is the way to get the exact one. The warning appears when the accepted residual exceeds 1e-8.
- **Evidence**: docs/REVIEW2.md (perfect-foresight options one by one: endval + steady, 1.2e-3 entirely Dynare's terminal steady state).
- **Switch**: none; JDyn reproduces Dynare in both settings.

<a id="dynare-bug-backward-lagged-exogenous-history"></a>
### `backward-lagged-exogenous-history`: backward models: history of the auxiliary variable of a lagged exogenous variable

- **Dynare 7.2** (+backward_model/initialize.m): backward_model.initialize reads the history of the auxiliary variable of a lagged exogenous variable (type 3) at M_.exo_histval(M_.orig_endo_nbr+i), an element of another variable.
- **JDyn by default**: uses the exogenous variable's own value.
- **Evidence**: test/test_gaps_backward.jl; test/test_dynare_bugs.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mcmc-estimated-params-bounds"></a>
### `mcmc-estimated-params-bounds`: estimated_params bounds stay in force during the MCMC

- **Dynare 7.2** (dynare_estimation_init.m:277-279,576, dynare_estimation_1.m:433-451, check_posterior_sampler_options.m:48-53, posterior_sampler_iteration.m:53): the manual and dynare_estimation_1.m ("Reset bounds as lb and ub must only be operational during mode-finding", set_mcmc_prior_bounds) say the lower and upper bounds of estimated_params apply to the mode-finding only; but check_posterior_sampler_options stores `posterior_sampler_options.bounds` (the prior support intersected with those bounds) at the first call and does not refresh it at the second, so posterior_sampler_iteration.m rejects (RWMH, TaRB, IMH) or steps out within (slice) the intersected bounds.
- **JDyn by default**: the sampler uses the prior's own support (`prior_trunc` applied), as set_mcmc_prior_bounds does.
- **Evidence**: test/test_mech3.jl (a chain whose proposals cross an estimated_params bound: accepted by default, rejected under replicate_dynare_bugs=true); Jacob's ruling, 8 Dec (docs/MECH3_PROGRESS.md).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gf-weight-floor"></a>
### `gf-weight-floor`: gaussian filter: 1e-6 added to every weight

- **Dynare 7.2** (nonlinear-filters/gaussian_filter.m): gaussian_filter.m:118 adds 1e-6 to every sample weight before the log-likelihood increment lik(t) = log(sum(SampleWeights)), so the likelihood is log(sum w + n*1e-6): a systematic shift that dominates where the predictive density is small. Everywhere else in nonlinear-filters/ the guard against zero weights is 1e-99.
- **JDyn by default**: no floor.
- **Evidence**: test/test_mech3.jl (the floor's effect on the log-likelihood; JDyn's replicated value equals Dynare's formula); Jacob's ruling, 8 Dec (docs/MECH3_PROGRESS.md).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pm3-filtered-variables-step"></a>
### `pm3-filtered-variables-step`: posterior smoother statistics: oo_.FilteredVariables is the first listed filter_step_ahead element

- **Dynare 7.2** (pm3.m): pm3.m builds oo_.FilteredVariables (the one-step-ahead forecast) from stock(1,:,2:n2+1,:), the first listed filter_step_ahead element, which is the one-step-ahead forecast only when that element is 1.
- **JDyn by default**: uses the one-step-ahead forecast (running it as an extra step when 1 is not listed).
- **Evidence**: Dynare 7.2 source (line 108); test/test_mech3.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pm3-k-step-ahead-variances"></a>
### `pm3-k-step-ahead-variances`: posterior smoother statistics: oo_.FilteredVariablesKStepAheadVariances holds the means

- **Dynare 7.2** (pm3.m): pm3.m line 324 stores Mean_filter_step_ahead in oo_.FilteredVariablesKStepAheadVariances (Var_filter_step_ahead is computed and unused).
- **JDyn by default**: stores the variances.
- **Evidence**: Dynare 7.2 source; test/test_mech3.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mcmc-jumping-covariance-file"></a>
### `mcmc-jumping-covariance-file`: MCMC_jumping_covariance from a file is inverted as if it were a Hessian

- **Dynare 7.2** (set_mcmc_jumping_covariance.m): set_mcmc_jumping_covariance.m treats the matrix `jumping_covariance` of a file as a Hessian (scaled inverse), although the manual says the file holds the covariance matrix.
- **JDyn by default**: uses the matrix as the covariance, as the manual says.
- **Evidence**: Dynare 7.2 source and manual; test/test_mech3.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mh-init-previous-mcmc-multichain-seeds"></a>
### `mh-init-previous-mcmc-multichain-seeds`: mh_initialize_from_previous_mcmc with several chains: Dynare stops on a struct-array field assignment

- **Dynare 7.2** (posterior_sampler_initialization.m): posterior_sampler_initialization.m:314-320 sets record.InitialSeeds = record0.LastSeeds (a 1 x Nblck struct array) and then record.InitialSeeds.algo = record0.InitialSeeds.algo (and .global_stream) without an index; with Nblck > 1 Octave 8.4 stops ("invalid dot name structure assignment because the structure array is empty. Specify a subscript on the structure array to resolve."). Dynare first switches to the earlier run's Nblck when the declared number differs.
- **JDyn by default**: assigns per chain, InitialSeeds(j).algo and .global_stream from record0.InitialSeeds(j), and continues the chains from the earlier run's last generator states.
- **Evidence**: Octave 8.4 two-chain run of estimation/fs2000_init_from_previous's model (the message above); test/test_ports6.jl (both modes).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-cvd-me-nodecomposition"></a>
### `cvd-me-nodecomposition`: Conditional decomposition with measurement error under nodecomposition

- **Dynare 7.2** (moments/compute_moments_varendo.m): compute_moments_varendo.m defines observable_name_requested_vars (the listed observed variables) at line 168, inside `if ~NoDecomposition`, but the conditional variance decomposition with measurement error uses it at line 260. With `nodecomposition`, `conditional_variance_decomposition` and a non-zero measurement error on a listed observed variable, Dynare 7.2 stops with "'observable_name_requested_vars' undefined" after the posterior or prior draws.
- **JDyn by default**: computes the decomposition with measurement error as the other branches define it.
- **Evidence**: Dynare 7.2 source (lines 168, 260); test/test_ports6.jl (both modes; pydyn's id and finding).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-particle-resampling-threshold"></a>
### `particle-resampling-threshold`: Particle filters: resampling_threshold is multiplied by the number of periods

- **Dynare 7.2** (nonlinear-filters/sequential_importance_particle_filter.m, auxiliary_particle_filter.m, conditional_particle_filter.m, gaussian_filter.m): the manual says that with `resampling=generic` resampling is triggered when the effective number of particles is less than `resampling_threshold` times the total number of particles. sequential_importance_particle_filter.m (line 113), auxiliary_particle_filter.m, conditional_particle_filter.m and gaussian_filter.m compare it with `resampling_threshold*sample_size`, the number of periods of the sample.
- **JDyn by default**: uses the number of particles (resamples when the two thresholds decide alike either way; the warning fires when they differ).
- **Evidence**: Dynare 7.2 source and manual; test/test_ports6.jl; test/test_nonlinear_estimation.jl (replicated = Dynare's per-period likelihoods).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-particle-sis-generic-no-resampling"></a>
### `particle-sis-generic-no-resampling`: sis with resampling=generic: particles not moved in a period without resampling

- **Dynare 7.2** (nonlinear-filters/sequential_importance_particle_filter.m): sequential_importance_particle_filter.m moves the particles to `tmp(mf0,:)` only in the branch `elseif ParticleOptions.resampling.status.none`: with `resampling=generic` and no resampling in a period (the effective number of particles above the threshold) the state vectors stay those of the previous period, so the next period's prediction starts from the old states.
- **JDyn by default**: moves the particles in every period.
- **Evidence**: Dynare 7.2 source; test/test_ports6.jl; test/test_nonlinear_estimation.jl (sis_generic cases, replicated).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-particle-stratified-resampling"></a>
### `particle-stratified-resampling`: resampling_method=stratified: the sorted uniforms are cumulative products of the uniforms

- **Dynare 7.2** (nonlinear-filters/resample.m, traditional_resampling.m): resample.m calls traditional_resampling(particles, weights, rand(size(weights))) with `weights` a column, and traditional_resampling.m computes fliplr(cumprod(noise.^(1./(number_of_particles:-1:1)))): a column to the power of a row is an N x N matrix, so the sorted uniforms are the cumulative products of the uniforms and nearly all particles receive index 1.
- **JDyn by default**: takes the power element by element (the order statistics of N uniforms).
- **Evidence**: Dynare 7.2 source; test/test_ports6.jl; test/test_nonlinear_estimation.jl (stratified cases, replicated).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-particle-apf-student-weights"></a>
### `particle-apf-student-weights`: apf: the first-stage weights concentrate on a few particles

- **Dynare 7.2** (nonlinear-filters/auxiliary_particle_filter.m): auxiliary_particle_filter.m computes z = sum(PredictionError.*(H\PredictionError),1), a squared Mahalanobis distance, and then uses (z.^2)./ddl in the Student-t density of the first-stage weights (the distance enters to the fourth power), with the density of one variable for several and the measurement-error covariance alone as scale: a few particles get all the weight.
- **JDyn by default**: a multivariate Student density (3 degrees of freedom) of the prediction errors at zero shocks, with scale ghu Q ghu' + H.
- **Evidence**: Dynare 7.2 source; test/test_nonlinear_corrected.jl; test/test_nonlinear_estimation.jl (apf cases, replicated). Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-nlkf-predictive-density"></a>
### `nlkf-predictive-density`: nlkf: the likelihood is not the predictive density of the observations

- **Dynare 7.2** (nonlinear-filters/nonlinear_kalman_filter.m): nonlinear_kalman_filter.m takes as density of period t a weighted sum of measurement-error densities N(y; y_i, H) over the sigma points, not the predictive density N(y; E[y], V[y]) that its own update uses: the log likelihood is wrong, by hundreds of points with small measurement errors, also for a linear model.
- **JDyn by default**: uses the Gaussian predictive density N(y; E[y], V[y]) of the update (exact for a linear model), with square-root updates.
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gf-measurement-timing"></a>
### `gf-measurement-timing`: gf: the density of y(t) is evaluated one period ahead

- **Dynare 7.2** (nonlinear-filters/gaussian_filter.m, gaussian_filter_bank.m): gaussian_filter.m evaluates the density of y(t) at the particles of s(t) iterated one period ahead without shocks, i.e. at E[y(t+1)|s(t)], whereas y(t) depends on s(t-1) and on the shocks of t: the likelihood and the filtered moments are wrong, also for a linear model.
- **JDyn by default**: a Gaussian proposal for (s(t-1), shocks of t) given y(t), with importance weights (exact for a linear model).
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gmf-measurement-timing"></a>
### `gmf-measurement-timing`: gmf: the density of y(t) is evaluated one period ahead; components drawn at random

- **Dynare 7.2** (nonlinear-filters/gaussian_mixture_filter.m, gaussian_mixture_filter_bank.m): gaussian_mixture_filter.m evaluates the density of y(t) at E[y(t+1)|s(t)] (as gaussian_filter.m) and draws the components of the next period at random.
- **JDyn by default**: a Gaussian sum filter: each component runs the corrected Gaussian filter and its weight is multiplied by its density of y(t); deterministic with sigma points.
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gmf-component-covariances"></a>
### `gmf-component-covariances`: gmf: the initial mixture understates the initial variance

- **Dynare 7.2** (nonlinear-filters/gaussian_mixture_filter.m): gaussian_mixture_filter.m starts from components whose covariance is the initial one divided by their number, with nearly equal means.
- **JDyn by default**: the initial mixture has the mean and the covariance of the initial distribution.
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gmf-shock-mixture-variance"></a>
### `gmf-shock-mixture-variance`: gmf: structural shocks with covariance 2Q

- **Dynare 7.2** (nonlinear-filters/gaussian_mixture_filter.m): gaussian_mixture_filter.m with mixture_structural_shocks=1 (the default) puts the full shock covariance Q around each sigma point of N(0,Q): the shocks have covariance 2Q (more with mixture_structural_shocks>1).
- **JDyn by default**: the shocks have covariance Q; mixture_structural_shocks>1 is refused.
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-cpf-proposal-state-space"></a>
### `cpf-proposal-state-space`: cpf: the proposal is drawn in the state space, where it is singular

- **Dynare 7.2** (nonlinear-filters/conditional_particle_filter.m, conditional_filter_proposal.m): conditional_particle_filter.m draws the state of t from a Gaussian approximation of its distribution given s(t-1) and y(t), which is singular when there are fewer shocks than states: the Cholesky factorisation fails (likelihood -Inf) or succeeds by rounding; above order 1 the draws do not satisfy the law of motion.
- **JDyn by default**: draws the shocks of t from their Gaussian approximation given y(t) and moves the particles with the law of motion.
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-cpf-murrayjonesparslow-timing"></a>
### `cpf-murrayjonesparslow-timing`: cpf with murrayjonesparslow weights: density one period ahead; wrong matrix with cubature or montecarlo

- **Dynare 7.2** (nonlinear-filters/conditional_particle_filter.m): conditional_particle_filter.m with cpf_weights=murrayjonesparslow evaluates the density of y(t) at E[y(t+1)|s(t)] and, with proposal_approximation=cubature or montecarlo, uses a matrix of the wrong dimension as predicted state variance.
- **JDyn by default**: exact importance weights p(y(t)|s(t-1),e) p(e) / q(e), with any proposal approximation.
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-particle-smooth-resampling"></a>
### `particle-smooth-resampling`: smooth resampling with several states puts all particles on one curve

- **Dynare 7.2** (nonlinear-filters/multivariate_smooth_resampling.m): multivariate_smooth_resampling.m sorts every orthogonalised component and pairs them by rank, so that all the new particles lie on one monotone curve; the components come from uncentred, unweighted moments.
- **JDyn by default**: whitens with the weighted mean and covariance, resamples each component and pairs them at random.
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-particle-pruned-initial-state"></a>
### `particle-pruned-initial-state`: pruned particle filters: the first-order part starts at the whole state

- **Dynare 7.2** (nonlinear-filters/sequential_importance_particle_filter.m, auxiliary_particle_filter.m): the particle filters with pruning start every component of the pruned state space at the whole initial state: the first-order part contains the constant of the second-order one.
- **JDyn by default**: the first-order part starts at the Gaussian deviation from the steady state.
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-nonlinear-singular-initial-covariance"></a>
### `nonlinear-singular-initial-covariance`: nonlinear filters reject a singular initial state covariance

- **Dynare 7.2** (estimation/non_linear_dsge_likelihood.m): non_linear_dsge_likelihood.m rejects (info 201) a singular covariance matrix of the initial states, which is legitimate when some states are exact functions of the others; whether chol notices the singularity depends on rounding.
- **JDyn by default**: accepts a positive semi-definite matrix (factor with zero columns).
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-particle-initialization-2-finite-check"></a>
### `particle-initialization-2-finite-check`: nonlinear_filter_initialization=2: infinite simulated states go unnoticed with pruning

- **Dynare 7.2** (estimation/non_linear_dsge_likelihood.m): non_linear_dsge_likelihood.m tests the simulated states with isnan || (isinf && ~pruning) (precedence of &&): with pruning an infinite simulated state goes unnoticed.
- **JDyn by default**: rejects (info 202) any NaN or Inf.
- **Evidence**: test/test_nonlinear_corrected.jl. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-check-calibrated-covariances-no-correlation"></a>
### `check-calibrated-covariances-no-correlation`: Calibrated shock covariances are dropped when only standard deviations are estimated

- **Dynare 7.2** (check_for_calibrated_covariances.m, set_all_parameters.m, set_parameters_locally.m): check_for_calibrated_covariances.m looks for the calibrated off-diagonal entries of M_.Sigma_e inside `if estim_params_.ncx` (the block that removes the estimated correlations), whereas the measurement-error entries are looked for after the matching `if estim_params_.ncn` block, whatever ncn is. With only standard deviations estimated, set_all_parameters.m rebuilds Sigma_e from the standard deviations and M_.Correlation_matrix (which only `corr` statements set) and drops the covariances that were calibrated another way (`var e, u = 0.06;`). With neither standard deviations nor correlations estimated the likelihood has these covariances, but set_parameters_locally.m drops them at the draws of the posterior and prior moments and of the posterior IRFs.
- **JDyn by default**: keeps their value (the warning fires only when such a covariance exists).
- **Evidence**: Dynare 7.2 source; test/test_ports6.jl, test/test_bugs4_est.jl (both modes).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dsge-var-sample-size"></a>
### `dsge-var-sample-size`: DSGE-VAR: the sample size counts the dsge_varlag initial conditions

- **Dynare 7.2** (dsge_var_likelihood.m, var_sample_moments.m): dsge_var_likelihood.m takes NumberOfObservations = dataset_.nobs, but makedataset has added the dsge_varlag initial conditions to the dataset it hands over, while var_sample_moments.m fits the VAR on the observations after them (FirstObservation = dataset_.dates(1)+nlag, so Y has nobs - nlag rows of that dataset). The prior sample size dsge_prior_weight*T, the degrees of freedom and the divisor of SIGMA_u_tilde therefore count nlag observations the sums of cross products do not contain.
- **JDyn by default**: uses the number of observations the VAR is fitted on.
- **Evidence**: Dynare 7.2 source; test/test_dsge_var.jl (replicated = Dynare's likelihoods and modes); test/test_ports6.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-posterior-measurement-error-cholesky"></a>
### `posterior-measurement-error-cholesky`: Posterior forecasts: correlated measurement errors drawn with the upper Cholesky factor

- **Dynare 7.2** (prior_posterior_statistics_core.m): prior_posterior_statistics_core.m (lines 475-477) draws the measurement errors of the posterior forecast as chol(M_.H)*randn(nxs,horizon); chol is the upper factor U with U'U = H, so the draws have covariance U*U', which is not H when the measurement errors are correlated (its structural-shock twin at line 714 uses chol_S', and +forecasts/stochastic_classical.m draws randn'*chol(H), both right).
- **JDyn by default**: uses U' (the warning fires only when the measurement errors are correlated).
- **Evidence**: Dynare 7.2 source; test/test_ports6.jl (sample covariance of the draws, both modes).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dynare-solve-block-columns"></a>
### `dynare-solve-block-columns`: dynare_solve: blocks of a structurally singular system get the wrong columns

- **Dynare 7.2** (dynare_solve.m): with solve_algo=2 or 4 (the default), dynare_solve.m decomposes the Jacobian with [j1,j2,r,s] = dmperm(fjac) and solves the blocks from the last to the first; for block i it computes blockcolumns = s(i+1)-s(i) but then passes j1(j) and j2(j) with j = r(i):r(i+1)-1: the columns of the block are j2(s(i):s(i+1)-1). The two agree when every block is square. When the static Jacobian is structurally singular (a continuum of steady states, e.g. a unit root whose static equation is 0 = 0) the leading block has more columns than rows, so Dynare's solver runs on its first columns only and the blocks after it get columns shifted by the difference (the steady state then stays at the initial value of some variables, or Dynare fails).
- **JDyn by default**: selects each block's own columns (the warning fires when a non-square block is solved).
- **Evidence**: Dynare 7.2 source; pydyn's reference/ur_ss.mod (Octave 8.4); test/test_ports6.jl (both modes).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-csminwel-analytic-gradient"></a>
### `csminwel-analytic-gradient`: csminwel with an analytic gradient re-evaluates the gradient at x1 instead of the point it just tried

- **Dynare 7.2** (csminwel1.m lines 167, 200, 254): csminwel1.m with an analytic gradient (`analytic_derivation`) takes the gradients g2, g3 and gh from `penalty_objective_function(x1, ...)` instead of x2, x3 and xh (the gradient g1 is correctly taken at x1).
- **JDyn by default**: evaluates the gradient at the point it belongs to.
- **Evidence**: matlab/optimization/csminwel1.m:167, :200, :254 (`[~,cost_flag,g2] = penalty_objective_function(x1,...)`, same for g3 and gh); test/test_analytic.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ad-presample-score"></a>
### `ad-presample-score`: analytic_derivation: the steady-state part of the derivative Kalman filters accumulates the score of the presample periods

- **Dynare 7.2** (kalman_filter_ss.m, univariate_kalman_filter_ss.m): kalman_filter.m adds a period's score to DLIK only when t > presample, but once the gain has converged kalman_filter_ss.m (and univariate_kalman_filter_ss.m) add every period's score, presample periods included, so the score is not the derivative of the likelihood, which leaves them out.
- **JDyn by default**: skips the presample periods in the steady-state part too (the score is the gradient of the objective).
- **Evidence**: matlab/kalman/likelihood/kalman_filter_ss.m:99 and univariate_kalman_filter_ss.m:120 (`DLIK = DLIK + DLIKt;` without the `t>presample` test of kalman_filter.m:196 / univariate_kalman_filter.m:198); test/test_analytic.jl (score against central differences of the likelihood with presample).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ad-initial-covariance"></a>
### `ad-initial-covariance`: analytic_derivation: lik_init=2 with Harvey_scale_factor=0 drops the derivative of the initial covariance

- **Dynare 7.2** (dsge_likelihood.m (compute_analytic_derivation_info)): with lik_init=2 and Harvey_scale_factor=0 the initial covariance is T*0*T' + R*Q*R', which depends on the parameters, but compute_analytic_derivation_info fills DP only for lik_init=1 (zero otherwise).
- **JDyn by default**: uses DP = DOm, the derivative of R*Q*R'.
- **Evidence**: matlab/estimation/dsge_likelihood.m:986 (`DP=zeros(...)`), :997, :1051, :1110 (DP set under `options_.lik_init==1` only), against :280-281 (`Pstar = T*Pstar*T' + R*Q*R'`); test/test_analytic.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ad-measurement-error-score"></a>
### `ad-measurement-error-score`: analytic_derivation: the score for the standard deviation of a measurement error with calibrated covariances is wrong

- **Dynare 7.2** (dsge_likelihood.m (compute_analytic_derivation_info), set_all_parameters.m): set_all_parameters.m keeps calibrated covariances of the measurement errors at their value (estim_params_.calibrated_covariances_ME), but compute_analytic_derivation_info differentiates H(k,:)/sigma_k for every off-diagonal entry, including those calibrated covariances that do not move.
- **JDyn by default**: sets the derivative of the calibrated covariances to zero.
- **Evidence**: matlab/estimation/dsge_likelihood.m:1021-1022 (`DH(k,:,i+offset) = H(k,:) / sigma_k;`) against matlab/set_all_parameters.m:136 (calibrated_covariances_ME kept); test/test_analytic.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ident-autocovariance-derivative-lag"></a>
### `ident-autocovariance-derivative-lag`: The derivatives of the autocovariances at order 3 use the covariance of the wrong lag

- **Dynare 7.2** (+pruned_SS/pruned_state_space_system.m): pruned_state_space_system.m updates the covariance of the extended state before it differentiates the update, so the derivative of the transition matrix is multiplied with the covariance of the next lag (up to 54% off in as2007). Used by `identification(order=3)` and by the analytic derivatives of GMM at order 3.
- **JDyn by default**: differentiates the update itself; the derivatives agree with numerical ones.
- **Evidence**: test/test_identification_order.jl (each bug alone moves its own Jacobian away from the numerical one; replicated Jacobians equal Octave's).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ident-ghuss-derivative-permutation"></a>
### `ident-ghuss-derivative-permutation`: The derivative of ghuss at order 3 is put in the wrong order of the shocks

- **Dynare 7.2** (+identification/get_perturbation_params_derivs.m): get_perturbation_params_derivs.m turns the three indices of one term round (P_uu_u) instead of swapping two.
- **JDyn by default**: swaps the two shocks; the derivatives agree with numerical ones.
- **Evidence**: test/test_identification_order.jl (both settings; the true derivatives of BrockMirman_PertParamsDerivs.mod).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ident-fourth-moments-last-shock"></a>
### `ident-fourth-moments-last-shock`: At order 3 the derivatives of the fourth moments do not move with the last shock parameter

- **Dynare 7.2** (+pruned_SS/pruned_state_space_system.m): pruned_state_space_system.m takes the derivative of the fourth moments of the shocks for all shock parameters but the last (`<` for `<=`).
- **JDyn by default**: takes it for all of them.
- **Evidence**: test/test_identification_order.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ident-spectrum-shock-parameters"></a>
### `ident-spectrum-shock-parameters`: At order 3 the spectrum criterion of identification ignores that the decision rules move with the shock parameters

- **Dynare 7.2** (+identification/get_jacobians.m): with `analytic_derivation_mode` 0 and -2 get_jacobians.m lets the standard deviations and correlations move the covariance of the innovations only; at order 3 ghxss, ghuss and ghs2 move as well.
- **JDyn by default**: takes all derivatives of the pruned state space.
- **Evidence**: test/test_identification_order.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ident-dynamic-rank-third-derivatives"></a>
### `ident-dynamic-rank-third-derivatives`: At order 3 the rank test of identification on the dynamic model uses the second derivatives where the third belong

- **Dynare 7.2** (+identification/get_jacobians.m): get_jacobians.m stacks dg2 twice instead of dg2 and dg3.
- **JDyn by default**: stacks the derivatives of the third derivatives.
- **Evidence**: test/test_identification_order.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-j-test-includes-penalty"></a>
### `mom-j-test-includes-penalty`: The J test of method_of_moments includes the prior penalty

- **Dynare 7.2** (+mom/Jtest.m): with `penalized_estimator` and a last weighting matrix that is not the optimal one, Jtest.m evaluates the objective again with the optimal matrix and takes the value that was minimised, which includes the distance of the parameters from their priors.
- **JDyn by default**: takes the distance of the moments only.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-smm-variance-factor"></a>
### `mom-smm-variance-factor`: SMM's correction for simulation noise (1+1/tau) is missing from the standard errors, and the J test multiplies by it where the theory divides

- **Dynare 7.2** (+mom/standard_errors.m, +mom/Jtest.m, +mom/run.m): run.m stores the factor in options_mom_.mom.variance_correction_factor and standard_errors.m looks for it in options_mom_, so the standard errors are too small by sqrt(1+1/tau); Jtest.m multiplies the statistic by the factor, so it is too large by (1+1/tau)^2.
- **JDyn by default**: the variances carry the factor 1+1/tau and the J statistic is divided by it (Duffie and Singleton, 1993; Ruge-Murcia, 2012).
- **Evidence**: test/test_mom_rulings.jl (both settings); pydyn's Monte Carlo of 500 data sets (J has the mean 3.05 with 3 degrees of freedom).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-bounded-support-measurement-errors"></a>
### `mom-bounded-support-measurement-errors`: bounded_shock_support does not limit the measurement errors of SMM from above

- **Dynare 7.2** (+mom/run.m): run.m writes the lower cut twice for the measurement errors, so values above 2 stay.
- **JDyn by default**: cuts both sides at 2 standard deviations.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-duplicate-irf-periods"></a>
### `mom-duplicate-irf-periods`: matched_irfs accepts a period that two entries of one variable and shock give, and the later value silently replaces the earlier

- **Dynare 7.2** (+mom/matched_irfs_blocks.m): matched_irfs_blocks.m means to check all the periods of a variable and shock and checks the last entry only.
- **JDyn by default**: stops with Dynare's message about duplicate periods.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-irf-new-shocks-each-evaluation"></a>
### `mom-irf-new-shocks-each-evaluation`: IRF matching above order 1 draws new shocks at every evaluation, so the objective moves by itself

- **Dynare 7.2** (+mom/objective_function.m, stochastic_solver/irf.m): irf.m draws new shocks at every call: the objective differs between two evaluations at the same parameters, and the optimiser and the sampler work on a noisy function.
- **JDyn by default**: draws the shocks once, from a generator seeded with options_.mom.seed (as SMM does its own), and uses them in every evaluation, for the final responses too.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-irf-table-row-names"></a>
### `mom-irf-table-row-names`: The table that compares data and model impulse responses has the row names in another order than the numbers

- **Dynare 7.2** (+mom/display_comparison_moments_irfs.m): the rows are named in the order of the matched_irfs entries, the numbers come by shock, observed variable and period.
- **JDyn by default**: names each number; oo_.mom is right in both.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-jacobian-numerical-switch"></a>
### `mom-jacobian-numerical-switch`: analytic_jacobian alone does not switch to numerical derivatives when the steady state file changes estimated parameters

- **Dynare 7.2** (+mom/run.m): the analytic derivatives are then wrong, and run.m switches to numerical ones (analytic_derivation_mode=-2) only with analytic_standard_errors.
- **JDyn by default**: switches for analytic_jacobian too.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-prior-restriction-warning"></a>
### `mom-prior-restriction-warning`: The warning that endogenous prior restrictions are ignored needs both kinds of restriction

- **Dynare 7.2** (+mom/run.m): run.m tests `&&` where it means `||`, so the warning never comes for one kind of restriction alone.
- **JDyn by default**: warns for either kind; no numbers change.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-order-3-stops"></a>
### `mom-order-3-stops`: method_of_moments with order=3 or k_order_solver stops: options_mom_ has no field verbosity

- **Dynare 7.2** (+mom/default_option_mom_values.m, stochastic_solver/k_order_pert.m): default_option_mom_values.m builds options_mom_ without `verbosity`, which k_order_pert.m reads.
- **JDyn by default**: runs.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-analytic-standard-errors-stop"></a>
### `mom-analytic-standard-errors-stop`: analytic_standard_errors stops when the steady state file changes estimated parameters: options_mom_ has no field dynatol

- **Dynare 7.2** (+mom/default_option_mom_values.m, +identification/fjaco.m): run.m switches to analytic_derivation_mode=-2, whose finite differences read options_.dynatol.x, a field that options_mom_ lacks.
- **JDyn by default**: runs with numerical derivatives of the steady state and the model's Jacobians.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-irf-file-other-folder"></a>
### `mom-irf-file-other-folder`: IRF matching with an irf_matching_file in another folder stops after the estimation

- **Dynare 7.2** (+mom/run.m, +mom/check_irf_matching_file.m): run.m calls rmpath with a field that check_irf_matching_file.m did not store.
- **JDyn by default**: runs to the end.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-prior-restrictions-file"></a>
### `mom-prior-restrictions-file`: <fname>_prior_restrictions.m is not used by method_of_moments, and under Octave its presence breaks the saving of the results

- **Dynare 7.2** (+mom/default_option_mom_values.m, +mom/run.m): the file is registered as a function handle in options_mom_ and never called; Octave cannot save the handle.
- **JDyn by default**: warns that the file is not used, and saves.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-linear-higher-order-stops"></a>
### `mom-linear-higher-order-stops`: method_of_moments at order 2 or 3 on a linear model stops

- **Dynare 7.2** (+mom/objective_function.m, stochastic_solver/stochastic_solvers.m): the Hessian of a linear model is zero and the decision rules are those of order 1, but GMM and SMM go on to read ghxx and ghs2 and stop; IRF matching runs.
- **JDyn by default**: runs GMM, SMM and IRF matching at order 1 and says so.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-simplex-penalized"></a>
### `mom-simplex-penalized`: mode_compute=13 (lsqnonlin) with penalized_estimator stops at a parameter vector where the model cannot be solved

- **Dynare 7.2** (+mom/objective_function.m): lsqnonlin wants the same number of residuals at every point, and where the model cannot be solved objective_function.m returns those of the moments without those of the penalty ("nonconformant arguments").
- **JDyn by default**: returns all of them at the penalty value.
- **Evidence**: test/test_mom_rulings.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ad-calibrated-shock-covariance"></a>
### `ad-calibrated-shock-covariance`: analytic_derivation: the derivative for a shock standard deviation ignores that calibrated shock covariances stay constant

- **Dynare 7.2** (get_perturbation_params_derivs.m, set_all_parameters.m): with estimated shock correlations, set_all_parameters.m keeps calibrated shock covariances constant, while get_perturbation_params_derivs.m differentiates the covariance matrix at constant correlations, so the derivative with respect to a shock standard deviation counts a covariance that does not move.
- **JDyn by default**: removes that term (dSigma_e of the calibrated covariances is zero).
- **Evidence**: matlab/+identification/get_perturbation_params_derivs.m:733 (`dSigma_e(indpstderr(jp), kk, jp) = Correlation_matrix(...)*sqrt(Sigma_e(kk,kk))`) against matlab/set_all_parameters.m:125 (`Sigma_e(calibrated_covariances.position)=cov_value`).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ad-univariate-correlation"></a>
### `ad-univariate-correlation`: analytic_derivation: the univariate filter drops the derivative for a measurement-error correlation that is exactly 0

- **Dynare 7.2** (dsge_likelihood.m): dsge_likelihood.m takes the diagonal-H branch of the univariate filter whenever H is diagonal at the evaluation point; that branch keeps only the diagonal of DH, so the score of an estimated measurement-error correlation that happens to be exactly 0 is 0 instead of its true value.
- **JDyn by default**: uses the augmented state (the correlated-errors branch) whenever a measurement-error correlation is estimated.
- **Evidence**: matlab/estimation/dsge_likelihood.m:606-620 (`if all(all(abs(H-diag(diag(H)))<1e-14))` ... `tmp(j,:)=DH(j,j,:)`); test/test_analytic.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-kernel-density-repeated-draws-tolerance"></a>
### `kernel-density-repeated-draws-tolerance`: Kernel density bandwidth: repeated draws counted by an absolute tolerance on the values

- **Dynare 7.2** (mh_optimal_bandwidth.m (correction_for_repeated_draws: `while j<=n && draws(j)-draws(i)<2*eps`; the bandwidth = -2 branch), kernel_density_estimate.m, posterior_moments.m, pm3.m): mh_optimal_bandwidth.m multiplies the bandwidth by the Skold-Roberts correction for the repeated draws of a Metropolis-Hastings chain (`h = h*correction^(1/5)` for bandwidth 0, inside the plug-in for -1); correction_for_repeated_draws walks the SORTED VALUES of the series and counts j as a repeat of i while draws(j)-draws(i) < 2*eps, an absolute tolerance. On the parameter draws it finds the chain's repeats, but on a derived series (smoothed variable, theoretical moment, forecast) it is scale dependent (distinct values of magnitude 1e-3 can be closer than 4.4e-16, the same variable times 100 not) and platform dependent (whether the values at two identical draws are bit-identical, and whether two different draws give values a few ulps apart), and where the solution at a draw is not an exact function of it (discretionary_policy starts from the previous draw's solution) it finds almost none of the repeats, so the bandwidth is too narrow. bandwidth = -2 is unusable in Dynare 7.2: its branch divides by n^2 where n is undefined (`Ihat3 = -Ihat3/((n^2)*g3^7)`), so JDyn refuses it.
- **JDyn by default**: counts the repeats on the draws behind the values: correction = sum_g k_g^2 / n over the groups of identical rows of the parameter draws (by value, independent of the order) behind each density: the pooled kept draws for the parameter densities (also SMC), the B sub-draws (or the prior draws) for the pm3 densities, their theta for the posterior and prior theoretical moments; PointForecast and PointForecastME values depend on a (sub-draw, shock path) pair, all distinct, correction 1. Dynare's rule on the values stays in the MATLAB-callable `mh_optimal_bandwidth` (it receives the values only) and under `replicate_dynare_bugs=true`. Only the `density` fields change; the warning is raised only where the two rules differ.
- **Evidence**: test/test_dynare_bugs.jl and test/test_posterior_density_repeats.jl (corrected and replicated densities against Dynare's rule on values; groups by value in any order); pydyn dennis_1_estim check: 1,590 of 1,592 densities widen by 27-42% under discretionary_policy, none at all for AR(1) (pydyn docs/reports/2026-12-09-kernel-density-correction.md).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-estimation-init-logged-steady-state"></a>
### `estimation-init-logged-steady-state`: calib_smoother, prior and a direct dynare_estimation_init call after stoch_simul(loglinear): the steady-state solve starts from the logged steady state

- **Dynare 7.2** (dynare_estimation_init.m, evaluate_smoother.m (calib_smoother), prior.m, dynare_estimation.m (the undo)): stoch_simul with loglinear replaces oo_.steady_state by its logarithm and sets options_.logged_steady_state = 1; only dynare_estimation.m (so `estimation`) undoes that (lines 73-77). calib_smoother (evaluate_smoother.m), the `prior` command and a direct call of dynare_estimation_init.m do not: dynare_estimation_init.m (line 512, `evaluate_steady_state(oo_.steady_state, ...)`) solves the steady state from the logs as the initial guess and leaves options_.logged_steady_state = 1. For a model whose steady state is a = 1 the guess is log(1) = 0 and Dynare stops with "The steady state has NaNs or Inf." (info 22); a guess that is too far from the solution gives "Impossible to find the steady state" (info 20), and where the solve converges its iterates (so its last digits) are those of the logged start. The flag also stays 1 after the command, so the smoother's own steady-state logic (DsgeSmoother.m lines 842-857, set_Kalman_starting_values.m) takes the branch for a logged steady state.
- **JDyn by default**: undoes the logged steady state first (exp, flag 0), as dynare_estimation.m does, so the solve starts from the levels, with this warning.
- **Evidence**: matlab/estimation/dynare_estimation.m:73-77 (`if options_.logged_steady_state ... exp(oo_.steady_state) ... options_.logged_steady_state=0`) against matlab/estimation/dynare_estimation_init.m:512 and matlab/kalman/evaluate_smoother.m (no such undo); Octave 8.4 on test/data/r6/logss (a = 1 model: "The steady state has NaNs or Inf."; a far guess: info 20, sum of squared residuals 7.8779; a converging model: oo_.steady_state [1.0761132988939022 13.225475910968608 0.60000000280285415], options_.logged_steady_state still 1); test/test_r6.jl; pydyn's id.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-solvopt-one-parameter"></a>
### `solvopt-one-parameter`: mode_compute=101 (solvopt) with one estimated parameter: solvopt refuses n = 1 and returns before it sets f

- **Dynare 7.2** (optimization/solvopt.m (STARTING POINT block), estimation/dynare_estimation_1.m (the solvopt call)): solvopt.m rejects a starting point with max(size(x)) <= 1 ("Argument X has to be a row or column vector of dimension > 1"), prints the message and returns with exitflag = -2 before the output f is assigned; the caller (dynare_estimation_1.m) then stops with "'f' undefined" (Octave 8.4: `'f' undefined near line 1, column 13`).
- **JDyn by default**: reports solvopt's message ("SolvOpt error: Argument X has to be a row or column vector of dimension > 1.") with this warning, skips the optimisation (the mode stays at the starting value, exit flag -2) and goes on.
- **Evidence**: Octave 8.4 / Dynare 7.2 on test/data/r6/solvopt1/sv.mod (one estimated parameter, mode_compute=101): prints the two SolvOpt lines and stops with `'f' undefined near line 1, column 13`; test/test_r6.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-posterior-draw-qz-retry"></a>
### `posterior-draw-qz-retry`: prior_posterior_statistics (smoother draws): the retry with a looser qz_criterium after Blanchard-Kahn info 3 or 4 calls compute_decision_rules with three arguments

- **Dynare 7.2** (estimation/prior_posterior_statistics_core.m:229-234, stochastic_solver/compute_decision_rules.m (signature)): prior_posterior_statistics_core.m (run_smoother) loosens qz_criterium to 1 + (qz_criterium - 1)*10 after info 3 or 4 at a draw and calls compute_decision_rules(M_, opts_local, oo_), whereas the function takes (M_, options_, dr, endo_steady_state, exo_steady_state, exo_det_steady_state): the call stops with "'endo_steady_state' undefined".
- **JDyn by default**: makes the retry as intended (the same solve with the looser qz_criterium and the draw's steady state) and smooths the draw if it now solves; a draw that still fails stops as before (unable to smooth at draw k).
- **Evidence**: source reading (the signature has six arguments, line 233 passes three); the stop is reproduced under replicate_dynare_bugs on a draw with indeterminacy (test/test_r6.jl). Not run end to end in Octave 8.4.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-cycle-reduction-check"></a>
### `cycle-reduction-check`: dr=cycle_reduction: the mex always checks the residual and reports error 403 on a converged iteration

- **Dynare 7.2** (mex/sources/cycle_reduction/mexFunction.f08, matlab/stochastic_solver/dyn_first_order_solver.m): cycle_reduction.mex reads its fifth argument twice, as max_it and as the object `ch` whose presence switches the residual check on, so dyn_first_order_solver.m's call `cycle_reduction(A1, B1, C1, tol, maxiter)` (which passes no `ch`) always checks norm(A0 + A1 X + A2 X^2, 1) <= dr_cycle_reduction_tol and fails with error 403 ("converged to a solution that does not solve the matrix equation") where the residual exceeds the tolerance although the iteration converged (the check is not scale invariant: a model whose Jacobian has a large scale is enough); an exhausted iteration limit (401) or a NaN (402) is also reported as 403 when the residual is large.
- **JDyn by default**: does not check the residual (the m-file's behaviour, which the documentation describes: a failed iteration, 401 or 402, returns at once); with replicate_dynare_bugs=true the mex's flow, with the check. The warning fires only when the residual exceeds the tolerance.
- **Evidence**: mex/sources/cycle_reduction/mexFunction.f08 (`max_it = int(mxGetScalar(prhs(5)))` and `if (nrhs == 5) ... check = .true.`), dyn_first_order_solver.m:161 (the five-argument call); the id and wording are pydyn's; test/test_r5.jl (a badly scaled model: corrected result, warning, replicated 403).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-aim-code-to-info"></a>
### `aim-code-to-info`: aim_solver: a failed AIM solution stops with "'aimCode' undefined" instead of returning info 102..105

- **Dynare 7.2** (matlab/stochastic_solver/AIM_first_order_solver.m (`info(1) = convertAimCodeToInfo(aimCode);` l.137, `aimcode` l.96, local function `convertAimCodeToInfo` l.163)): AIM_first_order_solver.m ends a failed AIM run (aimcode 2 to 5, a Blanchard-Kahn failure of the Anderson-Moore algorithm) with `info(1) = convertAimCodeToInfo(aimCode)`, but the variable is `aimcode`: Octave (and MATLAB) stop with "'aimCode' undefined" instead of returning info 102 to 105 (and info(2) = 1e8), so the failure is an error even where the caller (an estimation's objective, the check of a model) would handle an info code.
- **JDyn by default**: returns the intended info code (aimcode 2 -> 102, 3 -> 103, 4 -> 104, 5 -> 105; 35 -> 135, 45 -> 145) with info(2) = 1e8, as a Blanchard-Kahn failure with that code; replicate_dynare_bugs=true stops with Dynare's error.
- **Evidence**: test/test_m2.jl (a model whose AIM solution has too many roots, both settings); pydyn bug id of the same name.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-osr-initial-check-vector-info"></a>
### `osr-initial-check-vector-info`: osr: the initial check tests `if info~=0` on a vector, so a model that cannot be solved at the initial values is not reported

- **Dynare 7.2** (matlab/optimal_policy/+osr/run.m (l.136), +osr/objective.m (exit_flag = 1, info(4))): osr/run.m:136 calls `[loss,info] = osr.objective(...)` and tests `if info~=0 print_info(...) else fprintf('OSR: Initial value of the objective function: %g')`; for a failed solve info is the 4-vector [code, info(2), 0, info(4)] (osr.objective), and `if` on a vector is true only when every element is non-zero, so with info(3) = 0 print_info is never reached: Dynare prints `OSR: Initial value of the objective function: 1e+08`, runs csminwel on the penalised objective (osr.objective keeps exit_flag = 1 on failure, so csminwel starts from 1e8 + info(4) instead of rejecting the start) and stops only in the final stoch_simul.
- **JDyn by default**: stops at the failed initial evaluation with print_info's message for the info code (unless `noprint`, where print_info is silent and the run goes on); replicate_dynare_bugs=true prints the initial value 1e+08, optimises the penalised objective and stops where Dynare stops.
- **Evidence**: source reading, Octave 8.4 run of a model that is indeterminate at the initial parameters (test/test_r6.jl, test/test_m1.jl); pydyn bug id of the same name.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-inv-gamma2-shifted"></a>
### `inv-gamma2-shifted`: Inverse gamma 2 prior with a shift: wrong mean and standard deviation

- **Dynare 7.2** (distributions/inverse_gamma_specification.m (type 2)): inverse_gamma_specification.m computes the scale of an inverse gamma 2 prior as s = 2*mu*(1+mu2/sigma2), with the mean mu where the distance to the lower bound mu-lb is needed (nu, and both hyperparameters of the inverse gamma 1, use mu-lb): a prior with a third parameter (the shift) has another mean and another standard deviation than those asked for (1.0 and 0.3 for a mean of 0.6, a standard deviation of 0.1 and a shift of 0.4).
- **JDyn by default**: s = 2*(mu-lb)*(1+mu2/sigma2): the prior has the mean and the standard deviation asked for.
- **Evidence**: test/test_bugs4_est.jl (the moments of the prior; posterior mode and prior density equal Dynare's when replicated); Jacob's ruling, 23 Dec 2026. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-diffuse-corr-me-double-h"></a>
### `diffuse-corr-me-double-h`: Diffuse filter with correlated measurement errors: the errors are counted twice after a singular diffuse stage

- **Dynare 7.2** (estimation/dsge_likelihood.m (case 3 of the initialisation; section 4)): dsge_likelihood.m (lik_init=3, kalman_algo 0 or 3): when the multivariate diffuse filter meets a singular matrix, the diffuse periods are redone by the univariate filter, which adds correlated measurement errors to the state vector (their covariance goes into Q). kalman_algo stays 3, so the periods after the diffuse stage go through the multivariate filter with the augmented system and still with H: the measurement errors enter the forecast-error variance twice.
- **JDyn by default**: goes on with the univariate filter on the augmented system (as kalman_algo=4 does), where H is zero: the exact likelihood.
- **Evidence**: test/test_bugs4_est.jl (corrected: equal to kalman_algo=4; replicated: Dynare's mode and log density, with and without missing observations); Jacob's ruling, 23 Dec 2026. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-forecast-exo-det-order2-rows"></a>
### `forecast-exo-det-order2-rows`: forecast with varexo_det at order 2: the mean paths belong to other variables

- **Dynare 7.2** (stochastic_solver/simult_varexo_det.m, +forecasts/run.m): simult_varexo_det.m selects the rows of the listed variables (`y_=y_(ivar,:)`) in its order-1 branch only; at order 2 it returns the mean paths of all the variables in declaration order, and forecasts.run stores row i as the forecast of the i-th listed variable: oo_.forecast.Mean is another variable's path unless the list is the first declared variables in their order. The bands are those of the right variables.
- **JDyn by default**: stores each variable's own path.
- **Evidence**: test/test_bugs4_est.jl (replicated = Dynare's paths; corrected = the same forecast with the variables listed in declaration order); Jacob's ruling, 23 Dec 2026. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-simulated-moments-me-columns"></a>
### `simulated-moments-me-columns`: Simulated moments ignore measurement errors unless every observed variable has one

- **Dynare 7.2** (moments/disp_moments.m): disp_moments.m tests `if ~all(M_.H==0)`: M_.H is a matrix, the test is a row vector, and `if` on a vector is true only when all its elements are. One observed variable without a measurement error is enough for the others' errors to be ignored: no oo_.variance_decomposition_ME (and no random numbers drawn for the errors).
- **JDyn by default**: adds the measurement errors of the observed variables that have one.
- **Evidence**: test/test_bugs4_est.jl (replicated = Dynare's oo_; corrected: the shares of the errors against the population values); Jacob's ruling, 23 Dec 2026. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-stale-sigma-e-diagonal"></a>
### `stale-sigma-e-diagonal`: Conditional variance decomposition: the covariance of the shocks is dropped when M_.sigma_e_is_diagonal is out of date

- **Dynare 7.2** (moments/conditional_variance_decomposition.m, estimation/dynare_estimation_1.m (lines 139-143)): conditional_variance_decomposition.m uses only the variances of the shocks when M_.sigma_e_is_diagonal is true. That flag is written by the `shocks` blocks and by the estimation command, not when a MATLAB line changes M_.Sigma_e; and the estimation command sets it from M_.Correlation_matrix, which a covariance (`var e, u = 0.05;`) does not fill. In both cases a covariance that is in M_.Sigma_e is left out of the conditional variance decomposition (while oo_.variance_decomposition uses it).
- **JDyn by default**: looks at M_.Sigma_e itself.
- **Evidence**: test/test_bugs4_est.jl (both settings; corrected = the decomposition with the covariance declared in the shocks block); Jacob's ruling, 23 Dec 2026. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-reloaded-moments-old-drop"></a>
### `reloaded-moments-old-drop`: moments_varendo on a reloaded chain keeps the draws of the old burn-in

- **Dynare 7.2** (estimation/dynare_estimation_1.m, estimation/check_posterior_analysis_data.m, estimation/posterior_analysis.m): with load_mh_file and mh_replic=0, dynare_estimation_1.m deletes the files of the old posterior moments but not <fname>_posterior_draws*.mat; check_posterior_analysis_data.m compares only the dates of the files, finds the draws newer than the chains and computes the moments from them: the sub-sample that the earlier run drew with its own mh_drop (and sub_draws). A new mh_drop has no effect on oo_.PosteriorTheoreticalMoments; and as the default of sub_draws follows from mh_drop, only a part of the old draws may be used (fewer sub-draws than before), or none, all the moments being 0 (more).
- **JDyn by default**: draws a new sub-sample from the draws kept now when mh_drop or the number of sub-draws has changed (with neither changed it uses the stored draws, as Dynare does).
- **Evidence**: test/test_bugs4_est.jl (both settings); Jacob's ruling, 23 Dec 2026. Same id as pydyn.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-k-order-zero-exogenous"></a>
### `k-order-zero-exogenous`: k-order solver: derivatives taken with the exogenous variables at zero

- **Dynare 7.2** (mex/sources/libkorder/k_ord_dynare.cc (calcDerivativesAtSteady)): at order 3 and above, or with `k_order_solver`, KordpDynare::calcDerivativesAtSteady evaluates the derivatives with every exogenous variable at 0 instead of its steady state (`initval` / `endval`); k_order_welfare does the same. Where an exogenous variable has another steady state and enters nonlinearly, the decision rules belong to another point.
- **JDyn by default**: takes the derivatives at the exogenous steady state, as Dynare's own solver does at orders 1 and 2.
- **Evidence**: test/test_bugs4.jl (both settings; replicated rules equal Octave's). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-zero-exogenous"></a>
### `occbin-zero-exogenous`: OccBin: derivatives and constants taken with the exogenous variables at zero

- **Dynare 7.2** (+occbin/get_deriv.m): get_deriv.m evaluates the residuals and the Jacobian of every regime with `x = zeros(M_.exo_nbr)` instead of the exogenous steady state, so the constant of a binding regime (and, in a nonlinear model, its rules) belong to another point.
- **JDyn by default**: uses the exogenous steady state: a model with an exogenous constant g equals the same model with g written as a number.
- **Evidence**: test/test_bugs4.jl (both settings; the model with the constant written out gives JDyn's corrected numbers in Octave too). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-persistent-steady-state"></a>
### `occbin-persistent-steady-state`: OccBin: a second occbin_solver keeps the steady state and rules of the first when only the exogenous steady state changed

- **Dynare 7.2** (+occbin/solver.m (persistent sto_M, sto_dr)): solver.m stores the decision rules in a persistent variable and solves again only when `M_.params` changed; after a new `initval`/`endval` and `steady` with the same parameters it goes on with the old steady state and rules.
- **JDyn by default**: solves at the current steady state.
- **Evidence**: test/test_bugs4.jl (both settings). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-loglinear-korder-aux-nan"></a>
### `loglinear-korder-aux-nan`: loglinear with the k-order solver: NaN rows for auxiliary variables of lagged shocks

- **Dynare 7.2** (stochastic_solver/k_order_pert.m (lines 69-74)): k_order_pert.m divides the rows of ghx and ghu by the steady state of every variable, also of the auxiliary variables of lagged exogenous variables, which are not logged and whose steady state is 0 as a rule: their rows are NaN or Inf (and the columns of such states are multiplied by 0).
- **JDyn by default**: leaves the variables that are not logged in levels, as Dynare's solver at orders 1 and 2 does.
- **Evidence**: test/test_bugs4.jl (both settings). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-loglinear-flag-not-cleared"></a>
### `loglinear-flag-not-cleared`: stoch_simul after a loglinear run: exp() taken of a steady state that is in levels

- **Dynare 7.2** (stochastic_solver/stoch_simul.m (lines 49, 103-107, 446)): stoch_simul.m undoes the logs of an earlier loglinear run and clears `options_.logged_steady_state`, but ends with `options_ = options_old`, where the flag is still 1; `steady` leaves it at 1 as well. The next stoch_simul or estimation takes exp() of oo_.steady_state once more. The undoing also takes exp() of auxiliary variables of lagged exogenous variables, which were never logged (0 becomes 1).
- **JDyn by default**: undoes the logs once, for the variables that were logged.
- **Evidence**: test/test_bugs4.jl (both settings; replicated oo_.steady_state equals Octave's). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-planner-welfare-filtered"></a>
### `planner-welfare-filtered`: evaluate_planner_objective after stoch_simul with hp_filter or bandpass_filter: welfare from the filtered variances

- **Dynare 7.2** (optimal_policy/evaluate_planner_objective.m, moments/th_autocovariances.m): evaluate_planner_objective.m takes the variances of the states from disp_th_moments, which applies `options_.hp_filter` / `bandpass_filter` of an earlier stoch_simul: the welfare of a linear-quadratic problem then uses the variance of the filtered states (at order 2 it stops: no filtered moments).
- **JDyn by default**: uses the variances of the unfiltered states.
- **Evidence**: test/test_bugs4.jl (both settings). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-homotopy-mode-persists"></a>
### `homotopy-mode-persists`: steady(homotopy_mode=...) stays in force: a later plain `steady;` walks the homotopy again

- **Dynare 7.2** (steady.m (lines 41-103)): steady.m reads options_.homotopy_mode, which the statement set and nothing resets: a later `steady;` repeats the homotopy of homotopy_setup and so overwrites a parameter (or exogenous value) set in between with the final value of the block.
- **JDyn by default**: a plain `steady;` does not walk the homotopy again: it solves at the values in force.
- **Evidence**: test/test_bugs4.jl (both settings; replicated oo_.steady_state equals Octave's). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-observation-trends-not-reset"></a>
### `observation-trends-not-reset`: A second observation_trends block adds to the first

- **Dynare 7.2** (preprocessor/src/ComputingTasks.cc (ObservationTrendsStatement::writeOutput), compute_trend_coefficients.m): the driver written by the preprocessor empties options_.trend_coeff instead of options_.trend_coeffs, so an observed variable that only an earlier observation_trends block lists keeps its trend.
- **JDyn by default**: the last block counts: variables it does not list have no trend.
- **Evidence**: test/test_bugs4.jl (both settings; replicated smoother equals Octave's). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-logarithmic-reduction-unchecked"></a>
### `logarithmic-reduction-unchecked`: dr=logarithmic_reduction returns matrices that do not solve the model

- **Dynare 7.2** (mex/sources/logarithmic_reduction/mexFunction.f08, matlab/stochastic_solver/dyn_first_order_solver.m): the mex stops when its last increment is small and checks no residual, so for some models it returns decision rules that do not satisfy the model's equations, without an error.
- **JDyn by default**: checks the residual of the solution and stops with an error.
- **Evidence**: test/test_bugs4.jl (both settings; replicated rules equal Octave's). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-raftery-lewis-last-file"></a>
### `raftery-lewis-last-file`: Raftery-Lewis diagnostic computed on the last file of draws only

- **Dynare 7.2** (convergence_diagnostics/mcmc_diagnostics.m (line 197)): mcmc_diagnostics.m loads the draws of a chain file by file and passes the last loaded x2 to raftery_lewis: when a chain fills more than one file (options_.MaxNumberOfBytes) the earlier draws are left out.
- **JDyn by default**: uses the whole chain.
- **Evidence**: test/test_bugs4.jl (both settings). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-cvd-unsorted-periods"></a>
### `cvd-unsorted-periods`: conditional_variance_decomposition with unsorted or repeated periods gives NaN

- **Dynare 7.2** (moments/conditional_variance_decomposition.m): conditional_variance_decomposition.m walks through the horizons once and takes the periods in the order given: a period not above the one before it is never reached, and its column (and the later ones) is 0/0.
- **JDyn by default**: computes every period, in the order asked.
- **Evidence**: test/test_bugs4.jl (both settings; replicated NaN as Octave). Same id as pydyn; approved by Jacob, 23 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-nanmean-row-vector"></a>
### `nanmean-row-vector`: nanmean of a row vector does nothing under Octave

- **Dynare 7.2** (matlab/dseries/src/utilities/missing/nanmean/nanmean.m): without a dimension, the nanmean.m that Dynare uses under Octave averages down the columns of a row vector too and returns it unchanged: `nanmean([1 NaN 3])` gives `[1 NaN 3]`, and `demean` of a row vector gives zeros.
- **JDyn by default**: averages along the row (2 in the example).
- **Evidence**: test/test_rulings5.jl (both settings). Same id as pydyn; approved by Jacob, 25 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-get-irf-without-list"></a>
### `get-irf-without-list`: get_irf without a list of variables looks up the wrong fields

- **Dynare 7.2** (matlab/accessors/get_irf.m): get_irf.m takes the variables' names from the first fields of oo_.irfs instead of the fields of the shock asked for: unless the shock is the first one, it stops ("invalid use of undefined value") or returns other variables.
- **JDyn by default**: takes the fields of the shock.
- **Evidence**: test/test_rulings5.jl (both settings). Same id as pydyn; approved by Jacob, 25 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ident-spectrum-rank-rounding"></a>
### `ident-spectrum-rank-rounding`: Identification: the spectrum criterion counts rounding error as identified parameters

- **Dynare 7.2** (+identification/get_jacobians.m, checks.m, checks_via_subsets.m): the rank is taken from the sum over the frequencies of dO'dO; the sum's rounding error is above the tolerance, so parameters that are not identified can count as identified. With one white-noise observable, where the rank is 1, Dynare says 3.
- **JDyn by default**: takes the rank and the null space from the derivatives at all the frequencies below each other, whose rounding error the tolerance does cover (a warning where the rank differs).
- **Evidence**: test/test_rulings5.jl, test/test_identification.jl. Same id as pydyn; approved by Jacob, 25 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ident-prior-mc-one-observable"></a>
### `ident-prior-mc-one-observable`: identification(prior_mc) with one observed variable stops

- **Dynare 7.2** (+identification/analysis.m): the first analysis raises `ar` until there are as many moments as parameters, the draws are computed with the `ar` of the options, and the run stops with "MOMENTS(4): out of bound 3".
- **JDyn by default**: computes the draws with the `ar` of the first analysis.
- **Evidence**: test/test_rulings5.jl (both settings; equal to a run that asks for that `ar`). Same id as pydyn; approved by Jacob, 25 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ident-prior-mc-one-row-norm"></a>
### `ident-prior-mc-one-row-norm`: identification(prior_mc): sensitivity of a single row of derivatives

- **Dynare 7.2** (+identification/vnorm.m, +identification/run.m (lines 826 to 835)): vnorm.m of a matrix with one row is the norm over all the parameters, so with one non-zero row of derivatives every parameter gets the same number before scaling (1.4 times too large in the example examined).
- **JDyn by default**: one number for each parameter.
- **Evidence**: test/test_rulings5.jl (both settings). Same id as pydyn; approved by Jacob, 25 Dec 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gsa-fit-at-mode-mixes-series"></a>
### `gsa-fit-at-mode-mixes-series`: sensitivity(rmse=1): with two or more observed series the fit at the mode or posterior mean mixes series and dates

- **Dynare 7.2** (+gsa/monte_carlo_filtering.m): monte_carlo_filtering.m reshapes the one-step-ahead forecasts (series x time) to (time x series) without a transpose.
- **JDyn by default**: transposes them.
- **Evidence**: test/test_gsa.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gsa-first-likelihood-data"></a>
### `gsa-first-likelihood-data`: a later sensitivity command with other data computes the posterior kernel at the draws with the first data set

- **Dynare 7.2** (estimation/evaluate_likelihood.m): evaluate_likelihood.m keeps the data set it read first (persistent dataset_).
- **JDyn by default**: uses the data of the command.
- **Evidence**: test/test_gsa.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gsa-loglinear-r2-levels"></a>
### `gsa-loglinear-r2-levels`: sensitivity with loglinear: the R2 centres the logged series with the steady state in levels

- **Dynare 7.2** (+gsa/monte_carlo_filtering.m): the filtered series are in logs and the steady state subtracted from them is in levels.
- **JDyn by default**: subtracts the log of the steady state.
- **Evidence**: test/test_gsa.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gsa-screening-tex-names"></a>
### `gsa-screening-tex-names`: the Morris screening charts with TeX names label the bars with the names of other parameters

- **Dynare 7.2** (+gsa/reduced_form_screening.m): reduced_form_screening.m gives get_the_name the number of the parameter in M_.params instead of its position among the estimated parameters.
- **JDyn by default**: labels each bar with its own parameter.
- **Evidence**: test/test_gsa.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gsa-single-series-first-parameter"></a>
### `gsa-single-series-first-parameter`: with one observed series the RMSE trade-off figure shows the first parameter instead of the significant ones

- **Dynare 7.2** (+gsa/monte_carlo_filtering.m): squeeze(PPV(iy,:,:)) is a column then, so any() gives one value and find() gives 1.
- **JDyn by default**: shows the significant parameters.
- **Evidence**: test/test_gsa.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gsa-reduced-form-needs-tex"></a>
### `gsa-reduced-form-needs-tex`: reduced-form mapping with a threshold, and the screening of reduced-form coefficients, stop unless options_.TeX = 1

- **Dynare 7.2** (+gsa/run.m, reduced_form_mapping.m, reduced_form_screening.m): run.m fills the TeX names of namendo, namexo and namlagendo only with options_.TeX, and both analyses read them always.
- **JDyn by default**: runs without options_.TeX.
- **Evidence**: test/test_gsa.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gsa-likelihood-only-stops"></a>
### `gsa-likelihood-only-stops`: sensitivity(rmse=1, lik_only=1) stops with "'r2_MC' undefined"

- **Dynare 7.2** (+gsa/monte_carlo_filtering.m): monte_carlo_filtering.m plots r2_MC whatever lik_only is, and computes it only without it.
- **JDyn by default**: does the likelihood filtering and goes on.
- **Evidence**: test/test_gsa.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gsa-screening-prior-file"></a>
### `gsa-screening-prior-file`: Morris screening with neighborhood_width stops: it reads <fname>_prior.mat, the sample is in <fname>_mc.mat

- **Dynare 7.2** (+gsa/reduced_form_screening.m): reduced_form_screening.m loads the prior sample whatever sample was made.
- **JDyn by default**: reads the sample that was made.
- **Evidence**: test/test_gsa.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-bvar-irf-impact-not-transposed"></a>
### `bvar-irf-impact-not-transposed`: bvar_irf with Cholesky identification: the responses after impact are wrong

- **Dynare 7.2** (+bvar/irf.m): irf.m carries the rows of its first response forward but starts from the lower Cholesky factor itself, whose columns are the shocks: all responses after the first period are not those of the identified shocks.
- **JDyn by default**: starts from the transpose, so that the responses are the companion matrix applied to the impact of each shock (SquareRoot is symmetric and not affected).
- **Evidence**: test/test_bvar.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-bvar-irf-fields-swapped"></a>
### `bvar-irf-fields-swapped`: oo_.bvar.irf holds the responses under swapped names

- **Dynare 7.2** (+bvar/irf.m): oo_.bvar.irf.<stat>.<variable>.<shock> holds the response of the variable <shock> to the shock in equation <variable> (the figures are right).
- **JDyn by default**: stores the response of <variable> to <shock> (at impact Dynare's two mistakes cancel, so this belongs with bvar-irf-impact-not-transposed).
- **Evidence**: test/test_bvar.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-bvar-prefilter-realized-values"></a>
### `bvar-prefilter-realized-values`: bvar_forecast with prefilter: the RMSE compares demeaned forecasts with data in levels

- **Dynare 7.2** (+bvar/toolbox.m, +bvar/forecast.m): toolbox.m demeans the sample but leaves the data after it in levels, so the RMSE is wrong.
- **JDyn by default**: takes the same mean off both (also in forecast_data.realized_val of bvar.toolbox).
- **Evidence**: test/test_bvar.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-bvar-one-draw-too-many"></a>
### `bvar-one-draw-too-many`: bvar_forecast makes bvar_replic + 1 draws

- **Dynare 7.2** (+bvar/forecast.m): makes bvar_replic + 1 draws and picks the bounds of the band as if there were bvar_replic.
- **JDyn by default**: makes bvar_replic draws.
- **Evidence**: test/test_bvar.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-bvar-explosive-share-percent"></a>
### `bvar-explosive-share-percent`: bvar_forecast: the share of explosive draws is a fraction called percent

- **Dynare 7.2** (+bvar/forecast.m): prints the fraction of explosive draws (0.125) and calls it percent.
- **JDyn by default**: prints the percentage.
- **Evidence**: test/test_bvar.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-bvar-one-period-forecast"></a>
### `bvar-one-period-forecast`: bvar_forecast with forecast = 1 returns every draw as mean, median and variance

- **Dynare 7.2** (+bvar/forecast.m): squeeze of a one-period array is a column, so Mean and Median (with shocks) and Var hold one number per draw.
- **JDyn by default**: takes them over the draws.
- **Evidence**: test/test_bvar.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-bvar-first-obs-needed"></a>
### `bvar-first-obs-needed`: Every BVAR command stops unless first_obs is given

- **Dynare 7.2** (+bvar/toolbox.m): the default of options_.first_obs is NaN and the command stops in dataset(nan,_).
- **JDyn by default**: starts at the first observation.
- **Evidence**: test/test_bvar.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-bvar-one-dummy-block"></a>
### `bvar-one-dummy-block`: A BVAR with one variable, one lag and bvar_prior_omega=0 stops

- **Dynare 7.2** (+bvar/toolbox.m): varprior stops on the size of its single block of dummy observations (dimy(3): out of bound).
- **JDyn by default**: runs.
- **Evidence**: test/test_bvar.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-added-measurement-error"></a>
### `pinfo-added-measurement-error`: Partial information: an added measurement error

- **Dynare 7.2** (partial_information/PCL_Part_info_irf.m, PCL_Part_info_moments.m): stoch_simul(partial_information) adds a measurement error of variance 1e-6 to every variable when the model declares none, whatever the size of the shocks: with shocks of 0.1% the responses of a model solved by hand are 20 to 40% off.
- **JDyn by default**: adds none, unless `options_.partial_information_measurement_error` (JDyn's and pydyn's own option: a variance, or one for each name of `varobs`) sets one. Observed variables that carry no information of their own are left out of the inversion.
- **Evidence**: test/test_partial_info.jl: a model solved by hand with the scalar Kalman filter; 1e-6 set explicitly gives Dynare's numbers.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-singular-block"></a>
### `pinfo-singular-block`: Partial information: division by a singular block

- **Dynare 7.2** (partial_information/PCL_Part_info_irf.m, PCL_Part_info_moments.m): the filter divides by the block A22 of the reduced form (how expectations of the forward-looking variables depend on those variables today). It is singular in some ordinary models, and Dynare then returns rounding errors of any size.
- **JDyn by default**: stops with a clear error, or gives the ordinary solution where every variable is observed without error.
- **Evidence**: test/test_partial_info.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-responses-correlated-shocks"></a>
### `pinfo-responses-correlated-shocks`: Partial information: the impulse with correlated shocks

- **Dynare 7.2** (partial_information/PCL_Part_info_irf.m): the impulse is the diagonal of `Sigma_e^0.5` with the other shocks at zero: neither one standard deviation nor the Cholesky impulse of stoch_simul.
- **JDyn by default**: takes the column of the Cholesky factor.
- **Evidence**: test/test_partial_info.jl: with everything observed the ordinary responses.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-loglinear"></a>
### `pinfo-loglinear`: Partial information: loglinear leaves the levels

- **Dynare 7.2** (partial_information/dr1_PI.m, stochastic_solver/stoch_simul.m): with `loglinear` the steady state is logged and the responses and moments stay in levels.
- **JDyn by default**: gives log deviations.
- **Evidence**: test/test_partial_info.jl: with everything observed the ordinary loglinear solution.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-measurement-error-rows"></a>
### `pinfo-measurement-error-rows`: Partial information: measurement errors in the wrong places

- **Dynare 7.2** (partial_information/PCL_Part_info_moments.m): `M_.H` has one row for each observed variable and is added to a matrix with one row for each endogenous variable: "nonconformant arguments" unless every variable is observed, and with one observed variable its variance goes to every element.
- **JDyn by default**: puts it in the rows of the observed variables.
- **Evidence**: test/test_partial_info.jl: a measurement error of a noisy signal is the same as more noise.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-responses-no-measurement-error"></a>
### `pinfo-responses-no-measurement-error`: Partial information: the responses ignore the measurement errors

- **Dynare 7.2** (stochastic_solver/stoch_simul.m): the moments use the measurement errors, the responses do not (stoch_simul.m passes a zero matrix).
- **JDyn by default**: uses them in both.
- **Evidence**: test/test_partial_info.jl: a measurement error of a noisy signal is the same as more noise.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-unit-root-moments"></a>
### `pinfo-unit-root-moments`: Partial information: finite moments of unit root variables

- **Dynare 7.2** (partial_information/PCL_Part_info_moments.m): variables with a unit root get finite variances and correlations.
- **JDyn by default**: gives NaN, as stoch_simul does.
- **Evidence**: test/test_partial_info.jl: with everything observed the ordinary moments.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-explosive-info"></a>
### `pinfo-explosive-info`: Partial information: no stable solution reported as indeterminacy

- **Dynare 7.2** (partial_information/dr1_PI.m, PI_gensys.m): every failure of the Blanchard-Kahn conditions is reported as indeterminacy (info 4).
- **JDyn by default**: reports info 3, no stable equilibrium, with too many unstable roots.
- **Evidence**: test/test_partial_info.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-steady-state-parameters"></a>
### `pinfo-steady-state-parameters`: Partial information: parameters of the steady state file are not stored

- **Dynare 7.2** (partial_information/PCL_resol.m, stochastic_solver/stoch_simul.m): parameters that the steady state file sets are used in the solution but not stored in `M_.params`.
- **JDyn by default**: stores them.
- **Evidence**: test/test_partial_info.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-varobs-row"></a>
### `pinfo-varobs-row`: Partial information: options_.varobs set as a row

- **Dynare 7.2** (partial_information/PCL_Part_info_irf.m, PCL_Part_info_moments.m): after a MATLAB line `options_.varobs = {'s','w'};` only the first name counts as observed (`for i=1:rows(varobs)`).
- **JDyn by default**: uses every name.
- **Evidence**: test/test_partial_info.jl (both settings; replicated oo_ equal Octave's).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-near-singular"></a>
### `pinfo-near-singular`: Partial information: a badly conditioned but regular matrix

- **Dynare 7.2** (partial_information/PI_gensys.m, PI_gensys_singularC.m): a matrix with `rcond` below 1e-8 that has full rank is reduced 100 times without change, and Dynare stops ("'UAVinv' undefined") on a model that has a solution.
- **JDyn by default**: inverts it.
- **Evidence**: test/test_partial_info.jl: the same equations in other units.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-noprint"></a>
### `pinfo-noprint`: Partial information: noprint stops the command

- **Dynare 7.2** (stochastic_solver/stoch_simul.m): Dynare stops ("'PCL_varobs' undefined").
- **JDyn by default**: runs.
- **Evidence**: test/test_partial_info.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pinfo-nocorr"></a>
### `pinfo-nocorr`: Partial information: nocorr stops the command

- **Dynare 7.2** (partial_information/PCL_Part_info_moments.m): Dynare stops unless `ar=0` ("'DELTA' undefined").
- **JDyn by default**: runs.
- **Evidence**: test/test_partial_info.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-skew-missing-data"></a>
### `skew-missing-data`: Skewed shocks and missing observations

- **Dynare 7.2** (estimation/dsge_likelihood.m (`no_missing_data_flag`), kalman/kalman_smoother_pruned_skewed.m): with missing observations and `kalman_algo=5` the likelihood comes from the ordinary filter, which ignores the skewness of the shocks, without a word; the skewed smoother returns NaN.
- **JDyn by default**: differs from Dynare here on purpose: the filter and the smoother take account of skewness and missing data together. Each period uses the variables observed in it (a closed skew normal vector without some of its elements is still closed skew normal), and a period without observations is a prediction only.
- **Evidence**: test/test_skewed_shocks.jl: a one-state model by integration over a grid; with normal shocks the ordinary filter and smoother; replicated likelihood equal to the ordinary filter's.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-skew-filter-initial-state"></a>
### `skew-filter-initial-state`: filter_initial_state with the skewed filter puts the values at the wrong places

- **Dynare 7.2** (estimation/dsge_likelihood.m, estimation/set_Kalman_starting_values.m): set_Kalman_starting_values.m puts the initial values at the positions of the restricted state vector, but the filter of `kalman_algo=5` uses the full one, so other variables get them.
- **JDyn by default**: the values go to the variables they are given for.
- **Evidence**: test/test_skewed_shocks.jl: with normal shocks the corrected likelihood is the ordinary filter's.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-skew-lik-init-double-prediction"></a>
### `skew-lik-init-double-prediction`: lik_init 2, 4 and 5 with the skewed filter: the first prediction is made twice

- **Dynare 7.2** (estimation/dsge_likelihood.m, kalman/likelihood/kalman_filter_pruned_skewed.m, kalman/DsgeSmoother.m): for these options the initial covariance matrix belongs to the prediction for period 1; the skewed filter and smoother begin with a prediction and so make it twice: without any skewness the likelihood is not that of `kalman_algo=1`.
- **JDyn by default**: predicts once. With `lik_init=4`, and with `lik_init=2` and `options_.Harvey_scale_factor=0`, the shocks of period 1 keep their skewness; with a large initial variance (`lik_init=2`, and `lik_init=5` in a model with a unit root) the first state is normal with the covariance matrix of the option. `lik_init=5` without a unit root is not affected.
- **Evidence**: test/test_skewed_shocks.jl: with normal shocks the corrected likelihood is the ordinary filter's.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-skew-filter-singular-inverse"></a>
### `skew-filter-singular-inverse`: The skewed filter inverts a singular matrix

- **Dynare 7.2** (kalman/likelihood/kalman_filter_pruned_skewed.m, kalman/kalman_smoother_pruned_skewed.m): kalman_filter_pruned_skewed.m and kalman_smoother_pruned_skewed.m invert the covariance matrix of all endogenous variables with `pinv` in every period; with more variables than states and shocks it is singular, and rounding errors grow over the sample (Smets and Wouters, 40 variables, three skewed shocks: the log likelihood is off by 0.01 to 0.04, depending on the parameters).
- **JDyn by default**: works with the joint covariance matrix of the variables and the skewness dimensions, from which the inverse drops out (same likelihood, same approximation, same pruning).
- **Evidence**: test/test_skewed_moments.jl (both settings; the corrected densities against the same recursion in 60 digits).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-skew-smoother-rounding"></a>
### `skew-smoother-rounding`: The skewed smoother inverts rounding errors

- **Dynare 7.2** (kalman/kalman_smoother_pruned_skewed.m (`pinv`)): the pruned skewed Kalman smoother inverts singular matrices with a tolerance at rounding level, so singular values that are rounding errors count and the smoothed shocks depend on the computer (by up to 0.02 in 10 of 93 periods of Ireland's model).
- **JDyn by default**: takes singular values and variances below 1e-10 of their scale as zero.
- **Evidence**: test/test_skewed_shocks.jl: the corrected smoother gives the same shocks in both arithmetics.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-skew-calib-smoother-stale"></a>
### `skew-calib-smoother-stale`: calib_smoother with skewed shocks uses the distribution of an earlier command

- **Dynare 7.2** (cli/evaluate_smoother.m, kalman/DsgeSmoother.m): `calib_smoother(kalman_algo=5)` does not compute `M_.csn`, the distribution of the shocks: it uses the one of an earlier command, or stops if there was none.
- **JDyn by default**: uses the current calibration.
- **Evidence**: test/test_skewed_shocks.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-skew-overwrite-keeps-skewness"></a>
### `skew-overwrite-keeps-skewness`: shocks(overwrite) keeps the skewness of the shocks

- **Dynare 7.2** (preprocessor/src/Shocks.cc (ShocksStatement::writeOutput)): `shocks(overwrite)` resets the variances, correlations and deterministic shocks, but not the skewness coefficients of the earlier blocks (`M_.Skew_e`).
- **JDyn by default**: resets them too.
- **Evidence**: test/test_skewed_shocks.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-skew-mvncdf-columns"></a>
### `skew-mvncdf-columns`: skewed_kalman_mvnlogcdf='mvncdf' rejects every draw under Octave

- **Dynare 7.2** (kalman/likelihood/kalman_filter_pruned_skewed.m): the filter passes column vectors, which `mvncdf` of Octave's package takes for a sample of univariate points: it stops with two or more skewness dimensions, and every draw is rejected.
- **JDyn by default**: the option works.
- **Evidence**: test/test_skewed_shocks.jl (both settings; the likelihood with exact distribution functions against an integration over a grid).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-skew-mvncdf-scaling"></a>
### `skew-mvncdf-scaling`: mvncdf with three and more dimensions scales the covariance matrix by its trace

- **Dynare 7.2** (mvncdf.m of the Octave package statistics 1.6.3): a bug of Octave's package statistics 1.6.3, which Dynare calls: `mvncdf` divides the covariance matrix by the sum of the variances instead of the products of standard deviations. Four independent standard normal variables below 1 have the probability 0.501; the package says 0.912. This concerns the `csn_*` functions and the skewed filter with `'mvncdf'`.
- **JDyn by default**: divides by the products of the standard deviations.
- **Evidence**: test/test_skewed_shocks.jl: products of univariate probabilities.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-surgibbs-wishart-scale"></a>
### `surgibbs-wishart-scale`: `surgibbs`: scale of the inverse Wishart draw

- **Dynare 7.2** (surgibbs.m (`rand_inverse_wishart(m, nobs, chol(inv(resid'*resid/nobs)))`)): surgibbs.m divides the residual cross-product by the number of observations before it inverts it for the inverse Wishart draw, whose degrees of freedom are that number already: the draws of the residual covariance are too small by this factor, and the posterior standard deviations of the coefficients up to sqrt(nobs) times (5.6 to 10 times with 100 observations).
- **JDyn by default**: takes the cross-product.
- **Evidence**: test/test_semistructural.jl: an independent Gibbs sampler and the GLS standard errors.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-sur-standard-errors"></a>
### `sur-standard-errors`: Standard errors of `sur`

- **Dynare 7.2** (ols/sur.m): sur.m takes the standard errors from the unweighted regression (`s2*inv(X'*X)` with one residual variance for all equations), although the estimates are those of generalised least squares; the t-statistics are wrong with them.
- **JDyn by default**: gives the standard errors of the GLS estimator, `inv(X'*kron(inv(Sigma), I)*X)`.
- **Evidence**: test/test_semistructural.jl: GLS formulas on simulated data.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-sur-durbin-watson"></a>
### `sur-durbin-watson`: Durbin-Watson statistic of `sur`

- **Dynare 7.2** (ols/sur.m (`resid(2:dof) - resid(1:dof-1)`)): sur.m takes the differences of the residuals of the first equation only and divides by the sum of squares of all equations.
- **JDyn by default**: takes the differences within each equation.
- **Evidence**: test/test_semistructural.jl: the statistic computed by hand.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ols-term-sign-dropped"></a>
### `ols-term-sign-dropped`: A subtracted term without a parameter in an estimated equation

- **Dynare 7.2** (ols/parse_ols_style_equation.m): parse_ols_style_equation.m moves a term without a parameter to the left-hand side; for a transformed variable or a quotient (`- diff(z)`, `- z/2`) it drops the minus sign, so the equation estimated is another one (true coefficient 2, estimate 2.028).
- **JDyn by default**: keeps the sign.
- **Evidence**: test/test_semistructural.jl: data without error, whose coefficient is found exactly.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-contributions-parameter-names"></a>
### `contributions-parameter-names`: `plot_contributions`: parameters called `b`, `e`, `i`, `j`

- **Dynare 7.2** (plot_contributions.m): plot_contributions.m gives the parameters of the equation the names of its own workspace and then uses `b`, `e`, `i` and `j` itself: a parameter of one of these names has another value when the equation is evaluated, and the figure is wrong without an error.
- **JDyn by default**: evaluates the equation with the parameters' values.
- **Evidence**: test/test_semistructural.jl: contributions computed by hand.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-surgibbs-tags-ignored"></a>
### `surgibbs-tags-ignored`: `surgibbs` with a model name ignores the equation tags

- **Dynare 7.2** (surgibbs.m (`if nargin == 8`)): surgibbs.m passes the tags on only when it is called with exactly eight arguments: with a model name, the ninth, it estimates all equations, and a tag that does not exist goes unnoticed.
- **JDyn by default**: estimates the equations asked for.
- **Evidence**: test/test_semistructural.jl: both settings.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-surgibbs-sigma-not-stored"></a>
### `surgibbs-sigma-not-stored`: `surgibbs` does not store `M_.Sigma_e`

- **Dynare 7.2** (surgibbs.m): surgibbs.m computes the covariance matrix of the residuals and leaves it in a local variable, where `sur` stores it in `M_.Sigma_e`.
- **JDyn by default**: stores it.
- **Evidence**: test/test_semistructural.jl: the cross-product of the residuals at the posterior mean.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dyn-ols-update-params"></a>
### `dyn-ols-update-params`: `dyn_ols` with `update_params = false`

- **Dynare 7.2** (ols/dyn_ols.m): dyn_ols.m sets `update_params` to true in every branch, so it changes the model's parameters even when told not to.
- **JDyn by default**: leaves them; the estimates are in `oo_.ols`.
- **Evidence**: test/test_semistructural.jl: both settings.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gibbs-density-unsorted"></a>
### `gibbs-density-unsorted`: Bandwidth of the posterior densities of the Gibbs samplers

- **Dynare 7.2** (olsgibbs.m, surgibbs.m, mh_optimal_bandwidth.m): mh_optimal_bandwidth.m counts repeated draws in a loop that needs sorted draws; olsgibbs.m and surgibbs.m pass them as they come, the correction is then too large, and the density too smooth (bandwidth 0.444 instead of 0.305).
- **JDyn by default**: sorts the draws first.
- **Evidence**: test/test_semistructural.jl: Silverman's rule and the kernel sum computed directly.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-evaluate-lags-cut"></a>
### `evaluate-lags-cut`: `equation.evaluate` cuts lags and leads at the ends of the range

- **Dynare 7.2** (+equation/evaluate.m): evaluate.m takes the range of the data first and the lags and leads inside it: the first and last periods of the range are NaN although the data exist.
- **JDyn by default**: takes them from the data around the range.
- **Evidence**: test/test_semistructural.jl: the equation computed by hand.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-residual-removed-as-text"></a>
### `residual-removed-as-text`: Removal of a residual by its text

- **Dynare 7.2** (cherrypick.m, +equation/evaluate.m): cherrypick.m and evaluate.m remove a residual that is only there for the estimation (`used='estimationonly'`) with regexprep and no word boundaries: removing `ex` turns `b*ex1+u+ex` into `b*1+u+`.
- **JDyn by default**: removes the variable, whole names only, with the sign of its term.
- **Evidence**: test/test_semistructural.jl: both settings.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-aggregate-loses-tags"></a>
### `aggregate-loses-tags`: `aggregate` loses equation tags

- **Dynare 7.2** (aggregate.m): aggregate.m gives each equation the name of its variable; when the old name holds a character like `:`, or there is none, it replaces the whole line of tags (`[name='eq:x', foo='bar']` becomes `[name='x']`).
- **JDyn by default**: changes the name and keeps the other tags.
- **Evidence**: test/test_semistructural.jl: both settings; the replicated text is Octave's.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ols-param-names-unchecked"></a>
### `ols-param-names-unchecked`: Unknown parameter names in `param_names`

- **Dynare 7.2** (ols/common_parsing.m (`pn_found_cellstr_i = true`)): with one list of names per equation common_parsing.m marks the whole list as found as soon as one name is, so an unknown name next to a known one is accepted.
- **JDyn by default**: stops with Dynare's error.
- **Evidence**: test/test_semistructural.jl: both settings.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ols-parameter-named-i"></a>
### `ols-parameter-named-i`: A parameter called `i`, `j` or `Inf` in an estimated equation

- **Dynare 7.2** (ols/parse_ols_style_equation.m, lines 114 and 127 (`str2double(pname)`)): parse_ols_style_equation.m (`dyn_ols`, `sur` and the related commands) asks `~isnan(str2double(pname))` to find the numbers in a product, and str2double('i') is the imaginary unit: the term goes to the left-hand side as `i*x`. `y = i*x + b2*z + e1` gives the estimate 0.0189 - 0.0286i where 0.69873 is right, without an error; `y = i*x + e1` stops.
- **JDyn by default**: takes the name for a parameter. With `replicate_dynare_bugs` JDyn stops at such an equation and says why: it does not reproduce estimates that are complex numbers.
- **Evidence**: Octave 8.4 on both equations; test/test_semistructural.jl.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-kernel-density-grid-shift"></a>
### `kernel-density-grid-shift`: Posterior densities are shifted by up to one grid step

- **Dynare 7.2** (kernel_density_estimate.m (`xa = (data-lower_bound)/(upper_bound-lower_bound)*number_of_grid_points`)): kernel_density_estimate.m places a draw at `(x - lower)/(upper - lower)*n`, n steps for the grid of n points, but the points are n - 1 steps apart (`linspace(lower, upper, n)`): the curve is shifted to the right, by nothing at the lower end and by one step at the upper end. With 4,000 normal draws the largest error is 0.7 to 0.9% of the peak, and 0.19% without the shift.
- **JDyn by default**: counts n - 1 steps. Only the densities change (`oo_.posterior_density`, the `density` fields of moments, smoothed variables and forecasts, the figures), not the means, intervals or marginal densities.
- **Evidence**: test/test_semistructural.jl: Dynare's numbers bit for bit with replicate_dynare_bugs, the exact normal density without.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-surgibbs-five-arguments"></a>
### `surgibbs-five-arguments`: `surgibbs` with five arguments

- **Dynare 7.2** (surgibbs.m (`if nargin == 6`)): the documented call with five arguments stops with "'thin' undefined": the default is only set for six.
- **JDyn by default**: runs, with every draw kept.
- **Evidence**: test/test_semistructural.jl: both settings.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pooled-ols-no-common"></a>
### `pooled-ols-no-common`: `pooled_ols` without common parameters

- **Dynare 7.2** (ols/pooled_ols.m): without param_common and param_regex pooled_ols.m announces plain OLS and stops in its own call of dyn_ols, to which it passes a name where a cell of names is expected.
- **JDyn by default**: runs OLS equation by equation.
- **Evidence**: test/test_semistructural.jl: least squares computed directly.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-contributions-lead-message"></a>
### `contributions-lead-message`: `plot_contributions` on an equation with a lead

- **Dynare 7.2** (plot_contributions.m): the error message itself fails: "'lineno' undefined".
- **JDyn by default**: stops with the message Dynare meant to give.
- **Evidence**: test/test_semistructural.jl: both settings.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pruned-order3-autocovariances"></a>
### `pruned-order3-autocovariances`: Theoretical autocovariances of the pruned model at order 3 leave out one term

- **Dynare 7.2** (+pruned_SS/pruned_state_space_system.m, lines 1094 to 1105 (`tmp`, `Ai*tmp`)): pruned_state_space_system.m takes the innovations of the periods after t as uncorrelated with those of period t. One of them, the product of a first-order state and two shocks, is correlated with them, because the state contains the shocks of period t. The autocovariances and autocorrelations miss this part; the variances are right.
- **JDyn by default**: the complete formula. It concerns `stoch_simul(order=3, pruning)`, the method of moments, identification at order 3, posterior moments at order 3 and calls of pruned_SS.pruned_state_space_system.
- **Evidence**: test/test_rulings_29dec.jl: the exact covariances of a model with finite memory (Gauss-Hermite quadrature over all its shocks); Dynare's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-pruned-order3-spectrum"></a>
### `pruned-order3-spectrum`: identification(order=3): the spectrum criterion rests on a spectrum that does not add up to the variance

- **Dynare 7.2** (+identification/get_jacobians.m, +identification/numerical_objective.m, +pruned_SS/pruned_state_space_system.m): get_jacobians.m and numerical_objective.m take the innovations of the pruned state space as uncorrelated with the lagged state. At order 3 one of them is the product of the lagged first-order state and two shocks, whose mean given the past is the state times the covariance of the shocks. The spectrum does not integrate to the variance, and the ranks and the list of parameters that are not identified can be wrong.
- **JDyn by default**: moves this mean into the state matrices, so that the innovations are uncorrelated with the past: the spectrum integrates to the variance and has the autocovariances as Fourier coefficients. pruned_SS.pruned_state_space_system called from MATLAB lines returns Dynare's matrices.
- **Evidence**: test/test_white_spectrum.jl: the autocovariances of a polynomial of a Gaussian autoregression, a model where Dynare's rank is 3 and the right one 4, numerical derivatives; Dynare's numbers with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-smc-estimated-params-bounds"></a>
### `smc-estimated-params-bounds`: hssmc, dsmh and dime_mcmc: the bounds of estimated_params truncate the posterior

- **Dynare 7.2** (estimation/dynare_estimation_1.m, lines 420, 422 and 424; estimation/smc/hssmc.m, dsmh.m, estimation/dime.m (mh_bounds)): by the manual the lower and upper bounds in estimated_params only act in the mode search. dynare_estimation_1.m replaces them by the priors' bounds for the Metropolis-Hastings samplers only: hssmc, dsmh and dime_mcmc still get those of the mode search, and the posterior is zero outside them.
- **JDyn by default**: the priors' bounds (`prior_trunc` applied).
- **Evidence**: test/test_rulings_29dec.jl: the particles of the same model without bounds; test/test_smc_samplers.jl: Dynare's particles with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-mean-retry-without-steady-state"></a>
### `occbin-mean-retry-without-steady-state`: Posterior smoother with OccBin: the second try from the smoothed mean lacks the steady state

- **Dynare 7.2** (estimation/prior_posterior_statistics_core.m, line 310): with smoothed_state_uncertainty each draw starts from a random initial state. When the smoother fails there, Dynare tries the mean of the smoothed initial state, but gives its deviation from the steady state where the level is expected.
- **JDyn by default**: adds the steady state, as for the random initial states.
- **Evidence**: test/test_rulings_29dec.jl: from the smoothed mean the smoother of a model without binding periods returns the same path. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-smoother-binding-indicator"></a>
### `occbin-smoother-binding-indicator`: OccBin smoother: init_binding_indicator is replaced by zeros

- **Dynare 7.2** (kalman/missing_DiffuseKalmanSmootherH3_Z.m, line 207): `options_.occbin.smoother.init_binding_indicator` is overwritten with zeros unless `init_regime_history` is given too.
- **JDyn by default**: starts the search for the regimes from the indicator given, as the likelihood does with `options_.occbin.likelihood.init_binding_indicator`.
- **Evidence**: test/test_rulings_29dec.jl: Octave with the assignment made only when the indicator is empty; Dynare's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-extended-path-mc-initial-column"></a>
### `extended-path-mc-initial-column`: extended_path_mc: every replication starts from the first column of the initial conditions

- **Dynare 7.2** (ep/extended_path_mc.m (`initialconditions(:,1)`)): the function accepts one column of initial conditions per replication, checks their number, and then uses the first column for all of them.
- **JDyn by default**: column i for replication i.
- **Evidence**: test/test_rulings_29dec.jl: one call per replication; test/test_optrest_run.jl: Dynare's paths with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-loglinear-varexo-det-levels"></a>
### `loglinear-varexo-det-levels`: loglinear with varexo_det: the responses to the deterministic variables stay in levels

- **Dynare 7.2** (stochastic_solver/stochastic_solvers.m (`if options_.loglinear`), simult_varexo_det.m): stochastic_solvers.m puts ghx and ghu into logs and leaves dr.ghud in levels. In the forecast after estimation simult_varexo_det.m also takes the steady state in levels, so that logs and levels are mixed.
- **JDyn by default**: both in logs, like the rest.
- **Evidence**: test/test_rulings_29dec.jl: the same model written in logs; test/test_options_estimation.jl: Dynare's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ppf-updated-state-is-a-mean"></a>
### `ppf-updated-state-is-a-mean`: OccBin particle filter: the updated particles are means, not draws

- **Dynare 7.2** (+occbin/+ppf/state_importance_sampling.m, +occbin/pkf_conditional_density.m (`updated_sample.y11`)): after the update a particle holds the mean of the state given the data and its state of the period before. What the data leave open about the period's shocks is lost, and the particles stand for a distribution that is too narrow. Without effect where all particles are in the Kalman filter's regime, because its distribution is then taken instead.
- **JDyn by default**: draws the state from its distribution given the data (normal, with the covariance matrix of the particle's regime).
- **Evidence**: test/test_rulings_29dec_b.jl: a bound that is never reached, with particles that are always kept: likelihood and covariance matrix of the state are the Kalman filter's; test/test_occbin_ppf.jl: Dynare's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ppf-harmonic-mean-jacobian"></a>
### `ppf-harmonic-mean-jacobian`: OccBin particle filter: the likelihood from the slice sampler lacks a determinant

- **Dynare 7.2** (+occbin/+ppf/state_importance_sampling.m, mcmc_draws.m, marginal_density.m): where the slice sampler draws the state, the density of the data comes from a harmonic mean over draws in units of standard normal variables, without the determinant of that change of variables: the period's log likelihood is wrong by half the log determinant of the covariance matrix of the state (9 log points in the test model).
- **JDyn by default**: takes the determinant into account.
- **Evidence**: test/test_rulings_29dec_b.jl: importance sampling with 4001 particles in the same period; test/test_occbin_ppf.jl: Dynare's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ppf-redraw-keeps-weights"></a>
### `ppf-redraw-keeps-weights`: OccBin particle filter: a particle that is drawn again keeps its first weight

- **Dynare 7.2** (+occbin/+ppf/state_importance_sampling.m (the `while infox(1)` loop)): a particle whose update fails is drawn again, but the two densities in its importance weight stay those of the first draw.
- **JDyn by default**: computes them at the new draw.
- **Evidence**: test/test_rulings_29dec_b.jl: the weight terms are the densities at the particles' states; test/test_occbin_ppf.jl: Dynare's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ppf-setup-not-copied"></a>
### `ppf-setup-not-copied`: occbin_setup(particle_filtering, ...) has no effect

- **Dynare 7.2** (+occbin/setup.m): occbin.setup.m does not copy the options of the particle filter (`particle_filtering`, `filter_particle_*`, `filter_init_periods_using_particles`) and of `posterior_importance_sampling_*` into options_.occbin: the piecewise Kalman filter runs instead, without a message.
- **JDyn by default**: passes them on.
- **Evidence**: test/test_occbin_ppf.jl: the likelihood with the options of the statement equals that with `options_.occbin...` lines; Dynare's with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-bgp-params-12-decimals"></a>
### `bgp-params-12-decimals`: `bgp.write`: parameters rounded to 12 decimals

- **Dynare 7.2** (+bgp/write.m): bgp.write prints the parameters into bgpfun.m with `%16.12f`: a parameter loses its digits after the twelfth decimal, and one below 5e-13 becomes 0, so that the balanced growth path is computed at other parameters than the model's.
- **JDyn by default**: prints them with all their digits. (With no digit lost the file is Dynare's, and there is no warning.)
- **Evidence**: test/test_rulings_29dec_night_b.jl: the residual of the exact growth path is zero, 1.02 with Dynare's rounding; test/test_bgp.jl: Octave's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-realtime-decomp-forecast-params"></a>
### `realtime-decomp-forecast-params`: realtime_shock_decomposition with `forecast_params` stops

- **Dynare 7.2** (shock_decomposition/realtime_shock_decomposition.m): with `options_.shock_decomp.forecast_params` (a value for every parameter) and a forecast, realtime_shock_decomposition.m takes the sixth output of dynare_resolve, the parameters, for the decision rules and stops (`matrix cannot be indexed with .`).
- **JDyn by default**: uses the decision rules at these parameters in the forecast periods; the data periods are unchanged. replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_rulings_29dec_night_b.jl: the forecast of an autoregressive variable decays at the rate of forecast_params. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-realtime-decomp-backward-model"></a>
### `realtime-decomp-backward-model`: realtime_shock_decomposition with `forecast_params` stops in a model without leads

- **Dynare 7.2** (shock_decomposition/realtime_shock_decomposition.m, stochastic_solver/stochastic_solvers.m): the same call stops earlier in a model without forward-looking variables when options_.qz_criterium is empty (`check` and `stoch_simul` do not leave it set): stochastic_solvers.m compares the eigenvalues with an empty number (`nonconformant arguments`).
- **JDyn by default**: runs. replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_rulings_29dec_night_b.jl: as for realtime-decomp-forecast-params, in a backward-looking model. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-q2a-without-name-stops"></a>
### `q2a-without-name-stops`: Annual shock decomposition figures (`q2a`) without `name` stop

- **Dynare 7.2** (shock_decomposition/annualized_shock_decomposition.m): annualized_shock_decomposition.m defines the label of the growth rate only when `q2a.name` is given (with `type = 0`, `gname` and `tex_gname`), and stops (`'gtxt' undefined`).
- **JDyn by default**: labels the rows as Dynare's naming would: `<variable>_A`, and `G` (`PHI` for type 2) before it. replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_rulings_29dec_night_b.jl: the numbers are those of the same call with a name. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-q2a-aux-without-realtime-stops"></a>
### `q2a-aux-without-realtime-stops`: `q2a.aux` without a realtime decomposition stops

- **Dynare 7.2** (shock_decomposition/plot_shock_decomposition.m): plot_shock_decomposition.m asks for the decomposition of the auxiliary variable without `get_decomp_only` and receives the whole of oo_.
- **JDyn by default**: takes the quarterly decomposition of the variable, as the realtime branch does. replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_rulings_29dec_night_b.jl: the annual total is that of `quarterly2annual` on the two smoothed series, and the contributions add up to it. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-q2a-entry-without-aux-stops"></a>
### `q2a-entry-without-aux-stops`: squeeze_shock_decomposition stops on a `q2a` entry without `aux`

- **Dynare 7.2** (shock_decomposition/squeeze_shock_decomposition.m): squeeze_shock_decomposition.m reads the field `aux` of every entry of options_.plot_shock_decomp.q2a.
- **JDyn by default**: takes a missing field as no auxiliary variable. replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-plot-dates-outside-sample-stop"></a>
### `plot-dates-outside-sample-stop`: A plot date outside the sample stops the figures

- **Dynare 7.2** (shock_decomposition/plot_shock_decomposition.m): a `plot_init_date` or `plot_end_date` outside the sample stops inside the warning meant to report it (sprintf of a dates object).
- **JDyn by default**: warns: the figures start at the first period, or end at the last one; a date that leaves nothing to plot draws no figure. replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-q2a-type-4-complex"></a>
### `q2a-type-4-complex`: `q2a` type 4 of a series that changes sign gives complex numbers

- **Dynare 7.2** (shock_decomposition/quarterly2annual.m): the annual value is the fourth root of the product of four quarters. When the series changes sign within a year the product can be negative, and Dynare goes on with a complex number.
- **JDyn by default**: stops with a message that says why. With replicate_dynare_bugs the numbers are Dynare's, and the figures show the real parts.
- **Evidence**: test/test_rulings_29dec_night_b.jl; test/test_optrest_shockdec.jl: the real parts of Octave's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-plot-decomposition-forgets-dates"></a>
### `plot-decomposition-forgets-dates`: The decomposition figures forget the dates of the data

- **Dynare 7.2** (shock_decomposition/shock_decomposition.m:117, initial_condition_decomposition.m, plot_shock_decomposition.m): shock_decomposition.m puts the date of the first observation into its own copy of options_, which it does not return. Its own figure shows the calendar; those of plot_shock_decomposition and initial_condition_decomposition afterwards count from year 1 (from 1Q1 with a `type`), unless options_.initial_date was set. With `type=aoa` this changes the numbers: with data from 1990Q3 a year is the third quarter to the second of the next.
- **JDyn by default**: takes the date of the data (with `first_obs` and `set_time`); options_.initial_date counts first. Dynare's numbers stay for data without dates, for weekly and daily data, for a `type` with data that are not quarterly, and where plot_init_date and plot_end_date are written in them.
- **Evidence**: test/test_forecast_decompositions.jl (both settings; the annual figures equal those with options_.initial_date set to the date of the data).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-forecast-decomposition-list"></a>
### `forecast-decomposition-list`: shock_decomposition(forecast_type=...): variables that are not in the list

- **Dynare 7.2** (shock_decomposition/shock_decomposition.m:158-166): shock_decomposition.m fills the forecast periods for the variables of the command's list only. For the others, and the auxiliary variables, the total is 0 and `Initial values` is minus the sum of the shocks; it stops for a variable of the list that the forecast command left out.
- **JDyn by default**: every variable has its own forecast: the one in oo_, or the path of the same run from the same starting state. If the forecast in oo_ does not come from this run, or was changed, the variables that it lacks are NaN and a warning says so.
- **Evidence**: test/test_forecast_decompositions.jl (both settings; the corrected numbers equal those with all variables listed).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-forecast-decomposition-loglinear"></a>
### `forecast-decomposition-loglinear`: shock_decomposition(forecast_type=...) with loglinear

- **Dynare 7.2** (shock_decomposition/shock_decomposition.m:160,165): the forecast is in logs, but shock_decomposition.m subtracts the steady state in levels: the total and `Initial values` are off by log(ys) - ys.
- **JDyn by default**: subtracts the log of the steady state.
- **Evidence**: test/test_forecast_decompositions.jl (both settings; the corrected numbers equal those of the same model written in logs).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-forecast-decomposition-trend"></a>
### `forecast-decomposition-trend`: shock_decomposition(forecast_type=...): trends and data means of an estimation's forecasts

- **Dynare 7.2** (shock_decomposition/shock_decomposition.m, +forecasts/run.m): after estimation(forecast=N) the forecasts of the observed variables hold their observation trends and, with `prefilter`, the mean of the data (conditional_forecast with estimated parameters: the trends). The smoothed variables of a decomposition do not, but shock_decomposition.m subtracts only the steady state: `Initial values` jumps where the forecast starts.
- **JDyn by default**: takes trend and mean out, so that the sample and the forecast are both deviations. A forecast in oo_ that is not the one of this run, or was changed, is used as it is.
- **Evidence**: test/test_forecast_decompositions.jl (both settings; the corrected numbers equal those of options_.shock_decomp.forecast_periods, Dynare's those of Octave).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-conditional-decomposition-all-shocks"></a>
### `conditional-decomposition-all-shocks`: shock_decomposition(forecast_type=conditional) stops unless every shock is controlled

- **Dynare 7.2** (shock_decomposition/shock_decomposition.m:168): conditional_forecast stores the paths of the controlled shocks only, and shock_decomposition.m reads those of all shocks: it stops (`structure has no member 'ea'`).
- **JDyn by default**: runs, with the other shocks at zero. The conditional forecast is an average over random draws of these shocks; what is left of them (it falls with the square root of `replic`) is in `Initial values`.
- **Evidence**: test/test_forecast_decompositions.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-forecast-decomposition-line"></a>
### `forecast-decomposition-line`: shock_decomposition(forecast_type=...): the red line where the forecast starts

- **Dynare 7.2** (shock_decomposition/graph_decomp.m:200, graph_decomp_detail.m:246): graph_decomp.m and graph_decomp_detail.m draw it at gend - forecast_length + 1.5, a number of periods: one period late for an unconditional forecast (forecast_length counts the initial period of a conditional one only), and outside the figure when the axis shows dates.
- **JDyn by default**: draws it between the last period of the sample and the first of the forecast, on every axis.
- **Evidence**: test/test_forecast_decompositions.jl (both settings).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-smoother2histval-observation-trends"></a>
### `smoother2histval-observation-trends`: smoother2histval with observation_trends

- **Dynare 7.2** (smoother2histval.m): oo_.SmoothedVariables holds the observed variables with their trends, and smoother2histval.m copies them into the starting values of the model's variables, which have none: the trend reached at the end of the sample becomes a deviation from the steady state that dies out.
- **JDyn by default**: takes the trend out, also with `outfile`. The forecast is then that of the model's variables, without the trend.
- **Evidence**: test/test_forecast_decompositions.jl (both settings; the forecast continues the sample, Dynare's numbers are those of Octave).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-smoother2histval-prefilter"></a>
### `smoother2histval-prefilter`: smoother2histval with prefilter

- **Dynare 7.2** (smoother2histval.m): with `prefilter` the smoother works on data without their mean, and oo_.SmoothedVariables gets the mean back for the observed variables only. smoother2histval.m copies these values into the starting values of the model, where the observed variables have their steady state.
- **JDyn by default**: takes the mean of the data out and puts the steady state in, as Dynare's own forecast after an estimation does, also with `outfile` and in logs under loglinear. Forecasts from these starting values are in the units of the model, without the mean of the data; estimation(forecast=...) gives them at the level of the data.
- **Evidence**: test/test_forecast_decompositions.jl (both settings; the forecast continues the sample).
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-initval-decomposition-label"></a>
### `initval-decomposition-label`: initial_condition_decomposition: the contribution of all shocks is called "Initial values"

- **Dynare 7.2** (shock_decomposition/initial_condition_decomposition.m, graph_decomp.m, WriteShockDecomp2Excel.m): the last band of the figure, and the last contribution in the Excel file, is the smoothed value minus the contributions of the initial values: what all shocks contribute. Dynare calls it `Initial values`.
- **JDyn by default**: calls it `All shocks`, also in the detail figure and in the Excel file. With `init2shocks` it holds the initial values of the variables listed there too, and the label names them.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-initval-decomposition-file-names"></a>
### `initval-decomposition-file-names`: initial_condition_decomposition overwrites the Excel file of the shock decomposition

- **Dynare 7.2** (shock_decomposition/WriteShockDecomp2Excel.m): the figures are called `..._initval_decomposition_...`, but the Excel file has the name of the shock decomposition's, `..._shock_decomposition....xlsx`, and replaces it.
- **JDyn by default**: `..._initval_decomposition....xlsx`, like the figures.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dseries-backcast-first-variable"></a>
### `dseries-backcast-first-variable`: dseries: `backcast` starts every variable from the first variable's first value

- **Dynare 7.2** (dseries/src/@dseries/backcast_.m): backcast_.m writes `o.data(1)`: every variable is continued backwards from the first value of the first variable.
- **JDyn by default**: starts each variable from its own first value.
- **Evidence**: test/test_rulings_29dec_night_b.jl: numbers worked out by hand; test/test_optrest_dseries.jl: Octave's with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dseries-horzcat-tags"></a>
### `dseries-horzcat-tags`: dseries: `[a, b]` gives the variables of b the tags of a

- **Dynare 7.2** (dseries/src/@dseries/horzcat.m): for a tag that both series have, horzcat.m puts the values of `a` together with those of `a` again.
- **JDyn by default**: gives the variables of `b` their own values.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dseries-merge-tags"></a>
### `dseries-merge-tags`: dseries: `merge` gives a tag the values of another tag

- **Dynare 7.2** (dseries/src/@dseries/merge.m): merge.m (also `ds.x = series`) takes the tag of each series at the place of the name in the sorted union of the names. A tag gets another tag's values unless both series created their tags in the same, alphabetical order; Dynare stops when that place does not exist.
- **JDyn by default**: takes each tag by its name. replicate_dynare_bugs gives the wrong values, or stops, as Dynare does.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dseries-onesided-hp-parameter-stops"></a>
### `dseries-onesided-hp-parameter-stops`: dseries: `onesidedhptrend` with the option 'hpfilter' stops

- **Dynare 7.2** (dseries/src/@dseries/onesidedhptrend.m): onesidedhptrend.m passes the option to a function that does not take it. Only the option stops: a smoothing parameter alone works.
- **JDyn by default**: starts the filter from the two-sided HP trend, so that trend and cycle add up to the series. replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dseries-onesided-hp-start"></a>
### `dseries-onesided-hp-start`: dseries: the start of the one-sided HP filter with 'hpfilter'

- **Dynare 7.2** (dseries/src/@dseries/onesidedhpcycle_.m): the state of the filter is (trend(t|t-1), trend(t-1)). onesidedhpcycle.m starts it at the first two values h1, h2 of the two-sided trend, in reverse order of time.
- **JDyn by default**: starts it at (h1, 2 h1 - h2). The effect is small (about 1e-5), because the initial variance is large.
- **Evidence**: test/test_rulings_29dec_night_b.jl: the filter written out as a Kalman filter; test/test_optrest_dseries.jl: Octave's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-report-vspace-ends-section"></a>
### `report-vspace-ends-section`: Report: `addVspace` ends a section of several columns

- **Dynare 7.2** (reporting/@section/write.m): a vertical space that does not fall in the last column closes the table, and every element added after it is left out, without a message.
- **JDyn by default**: goes on with a new row.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-report-compile-errors-ignored"></a>
### `report-compile-errors-ignored`: Report: a failed LaTeX run is reported as a success

- **Dynare 7.2** (reporting/@report/compile.m): under Octave with `showOutput` (the default) compile.m does not see the status of the compiler, and says where the compiled report is when no PDF was made.
- **JDyn by default**: stops with Dynare's compile error.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-report-fan-chart-renames-series"></a>
### `report-fan-chart-renames-series`: Report: a fan chart renames the series it draws

- **Dynare 7.2** (reporting/@report_graph/writeGraphFile.m): writeGraphFile.m calls set_names on the series of a fan chart, which changes the object itself: the caller's dseries is afterwards called `1`, `2`, ..., and so are the columns of the graph's csv file.
- **JDyn by default**: renames a copy.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-report-data-table-title-dropped"></a>
### `report-data-table-title-dropped`: Report: a table filled with `addData` has no title

- **Dynare 7.2** (reporting/@report_table/writeTableFile.m): writeTableFile.m prints the `title` of a table of series, but not that of a table of data.
- **JDyn by default**: prints it.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-report-writecsv-file-name"></a>
### `report-writecsv-file-name`: Report: `writeCSV` writes into the current folder

- **Dynare 7.2** (reporting/@report_graph/writeGraphFile.m, @report_table/writeTableFile.m): the manual says `<graphDirName or tableDirName>/<name>.csv`. Dynare saves the name option without `.tex` in the current folder, `dynare_series.csv` when it is empty, so that graphs and tables overwrite each other's files.
- **JDyn by default**: writes what the manual says, under the report's `directory`.
- **Evidence**: test/test_rulings_29dec_night_b.jl; test/test_reporting.jl: Octave's files with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-report-sur-column-names"></a>
### `report-sur-column-names`: create_sur_report always stops

- **Dynare 7.2** (ols/create_sur_report.m): it passes `column_names` to addTable, which has no such option.
- **JDyn by default**: passes them to addData and makes the report. replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-report-graph-without-options"></a>
### `report-graph-without-options`: Report: a graph added without any option cannot be written

- **Dynare 7.2** (reporting/@report_graph/report_graph.m, writeGraphFile.m): `addGraph()` with no option leaves the title a character array, which writeGraphFile.m indexes with `{}`.
- **JDyn by default**: writes the graph. replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-report-latex-page-path"></a>
### `report-latex-page-path`: Report: a `latex` page does not compile unless `directory` is `.`

- **Dynare 7.2** (reporting/@page/write.m): @page/write.m puts the report's directory in front of the name of the file to include, but LaTeX runs inside that directory.
- **JDyn by default**: gives the name relative to it.
- **Evidence**: test/test_rulings_29dec_night_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-smc-smoother-overwritten"></a>
### `smc-smoother-overwritten`: hssmc and dsmh: the smoother at the posterior mean replaces the smoother over the draws

- **Dynare 7.2** (estimation/dynare_estimation_1.m): with `smoother` the smoothed series are first averaged over the posterior draws, and then overwritten by those of one smoother at the posterior mean: these samplers set mh_replic to 0, which dynare_estimation_1.m takes for a run without draws.
- **JDyn by default**: keeps the distributions over the draws (`oo_.SmoothedVariables.Mean`, `.HPDinf`, ...), as after Metropolis-Hastings.
- **Evidence**: test/test_rulings_29dec_b.jl: the means over the draws are the average of the smoother run at each of them; test/test_smc_samplers.jl: Dynare's results with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-hssmc-final-resampling-log-posterior"></a>
### `hssmc-final-resampling-log-posterior`: hssmc: log posterior and log likelihood belong to other particles after the last resampling

- **Dynare 7.2** (estimation/smc/hssmc.m, line 110 (`particles = particles(:,iresample)`)): in the last stage hssmc.m draws the particles again according to their weights, but leaves their log posteriors and log likelihoods in the old order. They reach the file of the particles, the draws' log posteriors and, with smc_posterior_mode_estimation, the choice of the mode.
- **JDyn by default**: moves them with the particles.
- **Evidence**: test/test_rulings_29dec_b.jl: the stored values are the log posterior and log likelihood at each particle; test/test_smc_samplers.jl: Dynare's file with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dime-missing-jacobian"></a>
### `dime-missing-jacobian`: DIME: the Jacobian of the parameter transformation is missing, so the draws do not follow the posterior

- **Dynare 7.2** (estimation/smc/dime.m (ptransform, the acceptance step, the ensemble weight)): dime.m moves the chains in a transformed parameter x (theta = lb + (ub-lb)/(1+exp(-x)) between two bounds, theta = lb + exp(x) above one) and accepts with the posterior density of theta alone. The density of x is that density times |d theta/d x|. Without the factor the draws of theta follow the posterior divided by (theta-lb)(ub-theta) (or by theta-lb) for each such parameter: they are pulled to the bounds, however long the chains.
- **JDyn by default**: adds the log Jacobian to the acceptance ratio of both kinds of proposals and to the weight of the ensemble in the adaptive proposal. `oo_.lprob`, the stored log posteriors and the mode stay those of the posterior of the parameters.
- **Evidence**: test/test_rulings_29dec_c.jl: a target with exact mean and variance, a posterior on a grid, and Metropolis-Hastings (720000 draws, beta, gamma, inverse gamma and normal priors): the corrected means are within 0.009 posterior standard deviations, Dynare's are off by up to 0.51. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dime-posterior-mean-divisor"></a>
### `dime-posterior-mean-divisor`: DIME: posterior mean and variance divided by the number of parameters

- **Dynare 7.2** (estimation/GetPosteriorMeanVariance.m (the isdime branch)): GetPosteriorMeanVariance.m turns the draws into parameters x draws and then divides by size(chains,1), the number of parameters: `oo_.posterior.metropolis.mean` and `.Variance` are too large by the factor draws/parameters. (`oo_.posterior_mean`, which the smoother and the forecast use, is right.)
- **JDyn by default**: divides by the number of draws.
- **Evidence**: test/test_rulings_29dec_c.jl: the mean and variance of the draws in the file; Dynare's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dime-initial-log-posterior"></a>
### `dime-initial-log-posterior`: DIME: the chains start with the log likelihood as their log posterior

- **Dynare 7.2** (estimation/smc/dime.m, smc_samplers_initialization.m): dime.m takes the third output of smc_samplers_initialization.m, the log likelihood, for the log posterior of the first ensemble. The log prior is missing until a chain moves for the first time, which changes what is accepted, the weight of the first ensembles and possibly the mode.
- **JDyn by default**: starts with log likelihood plus log prior.
- **Evidence**: test/test_rulings_29dec_c.jl: a chain that has not moved holds the log posterior at its starting point; Dynare's chains bit for bit with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dime-logpost-index"></a>
### `dime-logpost-index`: DIME: a draw used by the posterior analyses gets the log posterior of another draw

- **Dynare 7.2** (estimation/get_posterior_subsample.m): get_posterior_subsample.m numbers the draws among the kept iterations and reads `posterior.lprobs(DrawNumbers)`, an index into all the iterations: each draw is stored with the log posterior of another one, mostly from the discarded iterations. The parameter draws are right.
- **JDyn by default**: takes the draw's own log posterior.
- **Evidence**: test/test_rulings_29dec_c.jl: the log posterior computed again at each draw; Dynare's index with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dime-tune-one-more"></a>
### `dime-tune-one-more`: DIME keeps one iteration more than `tune`

- **Dynare 7.2** (estimation/GetAllPosteriorDraws.m, GetPosteriorMeanVariance.m, get_posterior_subsample.m, smc/trace_plot_dime.m): GetAllPosteriorDraws.m and the other readers take chains(end-tune:end,:,:), tune+1 iterations, and stop with an index error with tune = niter.
- **JDyn by default**: keeps exactly the last `tune` iterations (all of them with tune = niter; a tune below 1 is refused).
- **Evidence**: test/test_rulings_29dec_c.jl: sizes of the stored results in both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-online-pruning-states-stuck"></a>
### `online-pruning-states-stuck`: Online sampler with pruning at order 2: the pruned states never move

- **Dynare 7.2** (estimation/online/online_auxiliary_filter.m): online_auxiliary_filter.m computes the pruned states of the next period (`tmp_`) and never stores them: every period starts its second-order terms from the pruned states drawn before the first observation.
- **JDyn by default**: moves them with their particle.
- **Evidence**: test/test_rulings_29dec_c.jl: in a model whose rules at order 2 are exact with and without pruning, both give the same posterior means, and Dynare's differ; pydyn's particles in Octave mode. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-online-resampling-threshold"></a>
### `online-resampling-threshold`: Online sampler: the variance of the parameter step is frozen

- **Dynare 7.2** (estimation/online/online_auxiliary_filter.m (`variance_update`)): online_auxiliary_filter.m stops computing the variance of the Liu and West kernel once the effective number of particles is below options_.particle.resampling.threshold times the number of periods. Liu and West (2001) compute it in every period: with a frozen variance the cloud of parameters settles at that variance and not at the posterior's.
- **JDyn by default**: never freezes it. Nothing then keeps a cloud open that has collapsed: a run whose particles are down to a millionth of their first spread stops with advice (docs/ONLINE.md).
- **Evidence**: test/test_rulings_29dec_c.jl: pydyn's particles in Octave mode; the variance is computed in every period, or no longer. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-online-student-weights"></a>
### `online-student-weights`: Online sampler: wrong Student weights in the first stage

- **Dynare 7.2** (estimation/online/online_auxiliary_filter.m): `z = sum(PredictionError.*(H\PredictionError),1)` is already a squared distance, and the Student density with 3 degrees of freedom squares it again; it is also the density of one variable whatever the number of observed ones, with the measurement errors alone as scale.
- **JDyn by default**: the weights of the corrected auxiliary particle filter (`particle-apf-student-weights`): the Student density in as many dimensions as there are observed variables, with scale ghu*Q*ghu' + H, in logarithms.
- **Evidence**: test/test_rulings_29dec_c.jl: an AR(1) observed with noise, 40 periods, the posterior by numerical integration: with 3000 particles the root mean square errors of the two posterior means over 4 seeds are 0.12 and 0.14 posterior standard deviations, 0.80 and 0.64 with Dynare's weights. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-online-percentile-index"></a>
### `online-percentile-index`: Online sampler with second_resampling stops unless `particles` is a multiple of 40

- **Dynare 7.2** (estimation/online/online_auxiliary_filter.m): the bounds are temp(0.025*N), temp(0.5*N) and temp(0.975*N) of the sorted particles: an index that is not an integer stops the run.
- **JDyn by default**: takes the first order statistic at or above p*N; replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_rulings_29dec_c.jl: the bounds against the share of the particles at or below them. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-online-subplot-grid"></a>
### `online-subplot-grid`: Online sampler: the figure of the trajectories stops the run with 3, 7, 8, 13, ... parameters

- **Dynare 7.2** (estimation/online/online_auxiliary_filter.m): the grid is ceil(sqrt(n)) x floor(sqrt(n)) panels, too few for some n: `subplot` stops after the whole filter has run, also with `nograph`, which this figure ignores.
- **JDyn by default**: adds columns; replicate_dynare_bugs stops as Dynare does, before the run.
- **Evidence**: test/test_rulings_29dec_c.jl: the figure with 3 parameters. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-restrictions-variable-order"></a>
### `ms-restrictions-variable-order`: svar_identification: the restrictions count the variables in another order than the data

- **Dynare 7.2** (preprocessor/src/ComputingTasks.cc (SvarIdentificationStatement), ms-sbvar/identification/exclusions.m): the exclusions and restrictions number the variables in the order of the `var` statement, the data are in the order of `varobs`. With different orders the wrong coefficients are restricted (Dynare's own test_exclusions.mod, `var R Pie Y; varobs Y Pie R;`: "equation 1, Pie, Y" leaves out Pie and R and keeps Y).
- **JDyn by default**: puts the columns of Qi and Ri into the order of the data.
- **Evidence**: test/test_ms_sbvar.jl: the coefficients that are zero, and the estimate of the same model with both statements in one order. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-labels-variable-order"></a>
### `ms-labels-variable-order`: Markov-switching VARs: the figures name the series in another order

- **Dynare 7.2** (ms-sbvar/plot_ms_irf.m, plot_ms_forecast.m, plot_ms_variance_decomposition.m, plot_ms_variance_decomposition_error_bands.m): the series of ms_irf, ms_forecast and ms_variance_decomposition are in the order of `varobs`, their names are taken in the order of the `var` statement.
- **JDyn by default**: names them in the order of the data.
- **Evidence**: test/test_ms_sbvar.jl: the titles of the figures in both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-mdd-negative"></a>
### `ms-mdd-negative`: ms_compute_mdd reads a negative log density as -1

- **Dynare 7.2** (ms-sbvar/ms_compute_mdd.m): the regular expression that reads the result file knows no minus sign: `oo_.ms.mueller_log_mdd` is -1 where the file says -7.16e+02.
- **JDyn by default**: reads the number.
- **Evidence**: test/test_ms_sbvar.jl: `oo_` against the program's file with data times 100. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-oo-replaced"></a>
### `ms-oo-replaced`: Markov-switching VARs: every command replaces oo_.ms

- **Dynare 7.2** (ms-sbvar/set_ms_estimation_file.m): set_ms_estimation_file.m loads A0, Aplus, Zeta and Q over the whole of `oo_.ms`: the log densities of ms_compute_mdd are gone after the next command, and `maxparams`, built two lines before, never arrives.
- **JDyn by default**: keeps both. The warning comes only when a stored log density would be lost. A new `ms_estimation` drops the log densities in both settings, without a warning: they belong to the earlier estimation.
- **Evidence**: test/test_ms_sbvar.jl: the fields after the next command in both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-mean-center-ignored"></a>
### `ms-mean-center-ignored`: ms_compute_mdd(use_mean_center) has no effect

- **Dynare 7.2** (ms-sbvar/ms_compute_mdd.m, contrib/ms-sbvar/switch_dw/switching/dw_mdd_switch.c): the option is passed as `-use_mean`; the C program knows `-mean`.
- **JDyn by default**: passes `-mean`.
- **Evidence**: test/test_ms_sbvar.jl: the density changes with the option; it does not with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-simulation-tag-ignored"></a>
### `ms-simulation-tag-ignored`: simulation_file_tag is ignored

- **Dynare 7.2** (ms-sbvar/ms_irf.m, ms_forecast.m, ms_variance_decomposition.m): ms_irf, ms_forecast and ms_variance_decomposition with parameter_uncertainty check that the file of `simulation_file_tag` is there, and the program then reads the draws of `file_tag`.
- **JDyn by default**: uses the draws asked for.
- **Evidence**: test/test_ms_sbvar.jl: responses from two files of draws. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-mdd-output-tag"></a>
### `ms-mdd-output-tag`: ms_compute_mdd(output_file_tag) writes under another tag

- **Dynare 7.2** (ms-sbvar/ms_compute_mdd.m): the program writes under the simulation tag, over that run's file, and `oo_` gets nothing.
- **JDyn by default**: writes under the output tag and stores the densities.
- **Evidence**: test/test_ms_sbvar.jl: the files and `oo_` in both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-forecast-data-rows"></a>
### `ms-forecast-data-rows`: ms_forecast(data_obs_nbr): percentiles cut at the wrong rows

- **Dynare 7.2** (ms-sbvar/ms_forecast.m, reshape_ascii_forecast_data.m): the program writes the rows of the data as well as those of the forecast; the m-file cuts the percentiles without counting them, so forecast.mat and the figure mix percentiles (horizon 3, 2 data rows: row 1 of the second percentile is row 4 of the first).
- **JDyn by default**: cuts after data and horizon.
- **Evidence**: test/test_ms_sbvar.jl: the blocks of the program's file: the percentiles of the data rows are the data. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-seed-zero"></a>
### `ms-seed-zero`: Markov-switching VARs without set_dynare_seed: a random seed

- **Dynare 7.2** (ms-sbvar/ms_estimation.m and the other commands (`-seed`), contrib/ms-sbvar/utilities_dw/stat/dw_rand.cc): Dynare's default seed 0 means "seed at random" in the C programs: two runs of one file give other results.
- **JDyn by default**: passes 5489, the default of std::mt19937.
- **Evidence**: test/test_ms_sbvar.jl: two runs agree. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-regime-figures-overwritten"></a>
### `ms-regime-figures-overwritten`: Markov-switching VARs: the figures of all regimes have one file name

- **Dynare 7.2** (ms-sbvar/plot_ms_forecast.m, plot_ms_variance_decomposition.m): with `regimes` the forecast and variance decomposition figures of the regimes overwrite each other: only the last stays.
- **JDyn by default**: adds -regime-<k> to the file name.
- **Evidence**: test/test_ms_sbvar.jl: the files written in both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-forecast-figure-switch"></a>
### `ms-forecast-figure-switch`: sbvar(indxgforehat) is not read

- **Dynare 7.2** (ms-sbvar/msstart2.m, preprocessor/src/DynareBison.yy): the option (the manual's `indxgforhat` is a syntax error) is stored as `options_.ms.indxgforehat`, the m-files read `options_.ms.indxgforhat`: the figure is drawn whatever the option says.
- **JDyn by default**: follows the option.
- **Evidence**: test/test_ms_sbvar.jl: the figures drawn in both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-tex-begin-figure"></a>
### `ms-tex-begin-figure`: Markov-switching VARs: .tex files without \begin{figure}

- **Dynare 7.2** (ms-sbvar/dyn_save_graph.m): the files have `\end{figure}` only, and LaTeX stops on them.
- **JDyn by default**: writes both.
- **Evidence**: test/test_ms_sbvar.jl: the files in both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-irf-variable-list"></a>
### `ms-irf-variable-list`: ms_irf with a list of variables stops

- **Dynare 7.2** (ms-sbvar/plot_ms_irf.m, ms_irf.m): plot_ms_irf.m uses `var_list`, which does not exist there.
- **JDyn by default**: shows the variables named; replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_ms_sbvar.jl: both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-check-with-cholesky"></a>
### `ms-check-with-cholesky`: svar_global_identification_check stops after a Cholesky identification

- **Dynare 7.2** (ms-sbvar/svar_global_identification_check.m): with upper_cholesky or lower_cholesky it reads the exclusions, which are not there, and stops with "matrix cannot be indexed with {".
- **JDyn by default**: says that the model is identified; replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_ms_sbvar.jl: both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-transition-restrictions"></a>
### `ms-transition-restrictions`: markov_switching(restrictions=) never reaches the programs

- **Dynare 7.2** (ms-sbvar/ms_write_markov_file.m): the restrictions on the transition probabilities are ignored. (Without restrictions a regime can only be followed by itself or by a neighbouring one, up and down with equal probabilities. This is deliberate, Sims, Waggoner and Zha, FRB Atlanta WP 2006-22, equation 2, and stays in both settings, with a note for three regimes or more.)
- **JDyn by default**: uses the restrictions. The transitions not named are free, and the prior of staying is set for the number of moves left, so that the declared duration stays its prior mean. The programs can fix a probability at 0 or 1 only: others are refused. `options_.ms.ms_chain(1).restrictions = {};` after markov_switching gives a free matrix without restrictions.
- **Evidence**: test/test_ms_sbvar.jl: the transition matrices of the programs against the restrictions and the prior means. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ms-variance-colours"></a>
### `ms-variance-colours`: ms_variance_decomposition(no_error_bands) stops with more than eight variables

- **Dynare 7.2** (ms-sbvar/plot_ms_variance_decomposition.m): plot_ms_variance_decomposition.m has eight colours and stops at the ninth variable.
- **JDyn by default**: has more colours; replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_ms_sbvar.jl: figures of 8, 9 and 30 variables. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-het-irf-correlated-shocks"></a>
### `het-irf-correlated-shocks`: Heterogeneous agents: responses to correlated shocks leave out the correlation

- **Dynare 7.2** (+heterogeneity/simulate_irfs.m): simulate_irfs.m gives the shock the size cs(i,i) of the diagonal of the Cholesky factor cs of the covariance matrix and leaves all other shocks at zero: the first shock does not carry over to the others, and later ones are too small (13 % with a correlation of 0.5).
- **JDyn by default**: as stoch_simul: the whole column cs(:,i); with relative_irf that column over cs(i,i), times 100. `options_.irf_shock_alone = true;` (JDyn's and pydyn's own, off by default) gives each shock alone at its full standard deviation, whatever the order of declaration.
- **Evidence**: test/test_heterogeneity.jl: the responses computed by hand from `dr.G` and the covariance matrix; the order of declaration does not matter with irf_shock_alone. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-het-news-last-shock-lost"></a>
### `het-news-last-shock-lost`: Heterogeneous agents: a known sequence of shocks loses its last period

- **Dynare 7.2** (+heterogeneity/simulate_news_shocks.m): in a model with a lead simulate_news_shocks.m has no rows for the leads after the last shock: the path is one period short, and a single shock in period 1 stops with "Invalid simulation horizon".
- **JDyn by default**: adds the rows.
- **Evidence**: test/test_heterogeneity.jl: the path against `dr.G` times the shocks. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-het-irf-shocks-in-simulation"></a>
### `het-irf-shocks-in-simulation`: Heterogeneous agents: irf_shocks also removes shocks from the random simulation

- **Dynare 7.2** (+heterogeneity/simulate.m): irf_shocks chooses the responses to compute; simulate.m hands the same list to the stochastic simulation, which then leaves out the other shocks.
- **JDyn by default**: simulates with all shocks.
- **Evidence**: test/test_heterogeneity.jl: the path with irf_shocks equals the path without it. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-het-top-of-grid-derivative"></a>
### `het-top-of-grid-derivative`: Heterogeneous agents: no derivative where a choice is at the last grid point

- **Dynare 7.2** (mex/sources/heterogeneity (compute_expected_dx, compute_curlyDs)): with two states or more, compute_expected_dx and compute_curlyDs give zero for the slope with respect to a state whose choice is exactly at the last point of its grid; with one state, and in the time iteration, the slope is there.
- **JDyn by default**: computes it.
- **Evidence**: test/test_heterogeneity.jl: differences of the interpolated function just below the last point; Dynare's zero with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-het-dr-j-overwritten"></a>
### `het-dr-j-overwritten`: Heterogeneous agents: oo_.heterogeneity.dr.J is incomplete

- **Dynare 7.2** (+heterogeneity/solve.m): solve.m overwrites the entry of a variable that appears in an equation with several dates, and files the auxiliary equations under the last equation of the model.
- **JDyn by default**: stores every date, and the auxiliary equations under their own names. No code of Dynare or JDyn reads the field: the warning comes when MATLAB lines of the .mod file read it.
- **Evidence**: test/test_heterogeneity.jl: the entries of an equation with three dates. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-het-time-iteration-unconverged"></a>
### `het-time-iteration-unconverged`: Heterogeneous agents: policies that have not converged are accepted

- **Dynare 7.2** (+heterogeneity/compute_steady_state.m): compute_steady_state.m goes on with the policies when the time iteration reaches its iteration limit, and its report shows memory that was never set.
- **JDyn by default**: stops and says so.
- **Evidence**: test/test_heterogeneity.jl: both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-het-nan-residuals-pass"></a>
### `het-nan-residuals-pass`: Heterogeneous agents: NaN residuals pass the check of the steady state

- **Dynare 7.2** (+heterogeneity/load_steady_state.m, compute_steady_state.m): the comparison of the residuals with tolf is false for NaN. Dynare's own test ks_commands never sets its parameters, and all its responses are NaN.
- **JDyn by default**: stops and names the equations.
- **Evidence**: test/test_heterogeneity.jl: both settings. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-het-lagged-input-stops"></a>
### `het-lagged-input-stops`: Heterogeneous agents: a lag in the agents' equations only

- **Dynare 7.2** (+heterogeneity/solve.m): solve.m stops with an index error when an aggregate variable has a lag in the agents' equations and in no aggregate equation.
- **JDyn by default**: solves the model; replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_heterogeneity.jl: the responses equal those of the model with an auxiliary variable, which Dynare solves. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-het-steady-state-operator"></a>
### `het-steady-state-operator`: Heterogeneous agents: STEADY_STATE() stops

- **Dynare 7.2** (+heterogeneity/load_steady_state.m): load_steady_state.m evaluates the equations with an empty steady state.
- **JDyn by default**: runs; replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_heterogeneity.jl: the responses equal those of the model with a parameter in place of the steady state. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-het-d-grid-row"></a>
### `het-d-grid-row`: Heterogeneous agents: grids given as rows

- **Dynare 7.2** (+heterogeneity/check_steady_state_input.m): a grid taken from pol.grids for the distribution stays a row, and a later product stops with "nonconformant arguments".
- **JDyn by default**: takes it as a column; replicate_dynare_bugs stops as Dynare does.
- **Evidence**: test/test_heterogeneity.jl: the results equal those with columns. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-k-step-variance-regimes"></a>
### `occbin-k-step-variance-regimes`: OccBin smoother: variances of the k-step-ahead forecasts use one regime for the shocks

- **Dynare 7.2** (+occbin/kalman_update_algo_3.m, lines 301 to 305): with filter_covariance and forecasts two or more steps ahead, the transition matrix changes with the expected regime of each period, but the responses to the shocks stay those of the first forecast period.
- **JDyn by default**: both are those of each period's own regime. (The variances of the shocks are those of period t+1 for the whole horizon, as in Dynare.)
- **Evidence**: test/test_rulings_29dec_b.jl: the rules of each period's regime solved from the model's equations; test/test_occbin_smoother_opts.jl: Dynare's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-posterior-duration2"></a>
### `occbin-posterior-duration2`: OccBin posterior bands: the duration of the second constraint is a start

- **Dynare 7.2** (estimation/pm3.m): with two constraints pm3.m computes `duration2` as the start of the second constraint's regime.
- **JDyn by default**: computes the duration, as for the first constraint.
- **Evidence**: test/test_rulings_29dec_b.jl; test/test_occbin_posterior_bands.jl: Dynare's numbers with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-posterior-periodic-regimes"></a>
### `occbin-posterior-periodic-regimes`: OccBin posterior bands: regimes that do not belong to the smoothed series

- **Dynare 7.2** (+occbin/DSGE_smoother.m (`nargin==12`), estimation/prior_posterior_statistics_core.m): when the smoother's regimes alternate from pass to pass, the smoothed series are those of the last pass. For the posterior draws Dynare stores the regimes that came out of that pass instead of those that went into it: DSGE_smoother.m steps back only when it is called with the data set.
- **JDyn by default**: stores the regimes of the last pass, as for a single smoother.
- **Evidence**: test/test_rulings_29dec_b.jl. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-init-state-draw-no-proposal-density"></a>
### `init-state-draw-no-proposal-density`: Estimated initial states: the draws from the smoother do not follow the posterior distribution

- **Dynare 7.2** (estimation/draw_init_state_from_smoother.m): draw_init_state_from_smoother.m proposes initial states from the smoothed distribution and accepts them with the ratio of the posterior densities alone, without the densities of the proposal. It also goes on until five are accepted, and changes the proposal on the way. The initial states are then drawn from a distribution that is too narrow.
- **JDyn by default**: a fixed number of proposals, each accepted with the densities of the proposal taken into account. In a linear model every proposal from the smoothed distribution is then accepted, because it is the exact one.
- **Evidence**: test/test_rulings_29dec_b.jl: in a linear model the draws have the smoothed mean and covariance matrix; test/test_eis.jl: Dynare's chains with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-slice-initial-states-fixed-values"></a>
### `slice-initial-states-fixed-values`: Slice sampler with estimated initial states: the check of the states uses other deviations than the likelihood

- **Dynare 7.2** (estimation/set_init_state.m, slice_sampler.m, rotated_slice_sampler.m): when a parameter that changes the steady state moves, set_init_state.m checks the initial states' deviations from the old steady state and then leaves their values as they are, unless the check fails. Their deviations from the new steady state, which the likelihood uses, can then be impossible in the model.
- **JDyn by default**: the initial states keep their deviations from the steady state; their values move with it. When exact relations tie states to each other (w = c*y with an estimated c), their coordinates in the states' unconditional distribution are held fixed instead: Dynare moves some states with the parameter and leaves out the Jacobian of that change of variables, so that its chains have another posterior.
- **Evidence**: test/test_rulings_29dec_b.jl: in a model whose states are tied to each other the relation holds along the slice; test/test_slice_tied_states.jl: the exact posterior of a coefficient that ties states; test/test_eis.jl: Dynare's chains with replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-smoother-redux-zero-variances"></a>
### `smoother-redux-zero-variances`: smoother_redux: zero variances for some variables

- **Dynare 7.2** (kalman/DsgeSmoother.m (the reconstruction after `smoother_redux`)): with smoother_redux the smoother runs on the states and the observed variables, and the other variables are computed from them. Those that depend on lagged states only get their smoothed and updated values, but variances and covariances of zero (`filter_covariance`, `smoothed_state_uncertainty`); with OccBin's smoother all the other variables do.
- **JDyn by default**: computes them: the results are those without smoother_redux.
- **Evidence**: test/test_rulings_29dec_b.jl: Octave's numbers without smoother_redux; Octave's numbers with it under replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-redux-heteroskedastic"></a>
### `redux-heteroskedastic`: smoother_redux with heteroskedastic_filter: the first period's variances throughout

- **Dynare 7.2** (kalman/missing_DiffuseKalmanSmootherH1_Z.m (`QRt`, `ptmp`), missing_DiffuseKalmanSmootherH3_Z.m, DsgeSmoother.m): the updated values of the variables that are neither states nor observed, and their smoothed uncertainty, are computed with the shock variances of the first period, and the variances of their forecasts are zero.
- **JDyn by default**: uses each period's own variances: the results are those without smoother_redux.
- **Evidence**: test/test_rulings_29dec_b.jl: Octave's numbers without smoother_redux; Octave's numbers with it under replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-redux-updated-after-missing-period"></a>
### `redux-updated-after-missing-period`: smoother_redux: updated values after a period without observations

- **Dynare 7.2** (kalman/missing_DiffuseKalmanSmootherH1_Z.m, line 311 (`L(:,:,t)` for `L(:,:,st)`)): after a period without any observation, the updated values of the variables that depend on lagged states only are wrong: the recursion takes the transition matrix of the wrong period.
- **JDyn by default**: takes that of the period without observations: the results are those without smoother_redux.
- **Evidence**: test/test_rulings_29dec_b.jl: Octave's numbers without smoother_redux; Octave's numbers with it under replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-analytic-se-steady-state-parameters"></a>
### `mom-analytic-se-steady-state-parameters`: Analytic derivatives in GMM ignore parameters that the steady state sets

- **Dynare 7.2** (+mom/run.m, utilities/estimation/check_steady_state_changes_parameters.m): when the steady state file sets a parameter from estimated ones (a weight of leisure from a target for hours, say), analytic_standard_errors and analytic_jacobian take it as fixed, without a message: the derivatives are wrong. run.m switches to numerical derivatives of the model only when the steady state changes an estimated parameter.
- **JDyn by default**: looks at all parameters, and takes the derivatives of the model numerically, with the parameter moving, when the steady state sets one from the estimated ones.
- **Evidence**: test/test_mom_standard_errors.jl: standard errors computed with 50 digits from the model's equations; the numbers without the correction under replicate_dynare_bugs. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-slice-loglinear-initial-states-in-levels"></a>
### `slice-loglinear-initial-states-in-levels`: Slice sampler, loglinear: the rotated slice moves the initial states in levels

- **Dynare 7.2** (estimation/slice_sampler.m, rotated_slice_sampler.m, get_init_state_prior.m): with `draw_init_state_with_rotated_slice` and loglinear the directions, the steps and the density of the initial states are those of their logarithms, but the slice moves the levels: the states are drawn from another distribution.
- **JDyn by default**: moves the logarithms.
- **Evidence**: test/test_rulings_29dec_b.jl: the draws have the mean and variance of the smoothed logarithms, which are exact in this model. Jacob's ruling, 29 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-heteroskedastic-first-period"></a>
### `heteroskedastic-first-period`: heteroskedastic_shocks in the first period of the sample: the changed variances do not reach the first prediction

- **Dynare 7.2** (estimation/dsge_likelihood.m (`Pstar`), kalman/DsgeSmoother.m; kalman/likelihood/kalman_filter.m reads `Qvec(:,:,t+1)` only): the covariance matrix of the first prediction is made with the ordinary variances of the shocks. Changed ones for the first period are ignored by the likelihood; the smoother uses them for the shocks of that period only, which can then be impossible (a shock of 679 where the variable it moves is 5.7).
- **JDyn by default**: adds R (Q1 - Q) R' to that covariance matrix, in the likelihood and in the smoother. Without a change in the first period nothing differs. The smoother with diffuse periods, OccBin's piecewise smoother, OccBin's likelihood with first_period_occbin_update = 1 (the default) and the nonlinear filters were right already.
- **Evidence**: test/test_rulings_30dec.jl: the joint normal distribution of the states, the shocks and the data, for the likelihood and the smoothed and updated values; Octave's numbers with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-redux-filter-initial-state"></a>
### `redux-filter-initial-state`: smoother_redux forgets the initial state in the first period

- **Dynare 7.2** (kalman/missing_DiffuseKalmanSmootherH1_Z.m, lines 98, 326 and 384; missing_DiffuseKalmanSmootherH3_Z.m, lines 527 and 661): with smoother_redux and an initial state (filter_initial_state, or estimated initial states), the variables that depend on lagged states only are wrong in the first period. The state of period 0 from which they are computed leaves out the initial value (updated values), or has the prediction for period 1 in its place (smoothed values). With a known state of period 0 (lik_init=2, Harvey_scale_factor=0) the updated values are wrong without an initial state too: that state is given the uncertainty of the prediction.
- **JDyn by default**: uses the initial value: the results are those without smoother_redux.
- **Evidence**: test/test_rulings_30dec.jl: Octave's numbers without smoother_redux; Octave's numbers with it under replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-initial-state-moved-twice"></a>
### `occbin-initial-state-moved-twice`: OccBin: the likelihood starts from the initial state of the wrong period

- **Dynare 7.2** (estimation/dsge_likelihood.m, lines 258 and 284; kalman/likelihood/missing_observations_kalman_filter.m): with filter_initial_state the piecewise Kalman filter starts from the state set for period 0 moved one period forward, and moves it forward again: dsge_likelihood.m hands over the prediction for period 1, and with first_period_occbin_update = 1 (the default) the filter takes it for the state of period 0. With lik_init=2 it hands over the state of period 0 itself, which is right unless use_updated_regime = 0: then the first period's likelihood takes that state, and its covariance matrix, for the prediction. With a state of period 0 that is known exactly (lik_init=2, Harvey_scale_factor=0) and use_updated_regime = 0 this happens without filter_initial_state too: at the steady state the first period's prediction has no uncertainty.
- **JDyn by default**: starts from the state that the user set (or that is estimated), or from the steady state. Where no constraint is ever expected to bind the likelihood is that of the Kalman filter. The smoother starts from the right state in Dynare too.
- **Evidence**: test/test_rulings_30dec.jl: the joint normal distribution of the states, the shocks and the data, and the Kalman filter; Octave's numbers with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-heteroskedastic-filter-ignored"></a>
### `heteroskedastic-filter-ignored`: heteroskedastic_filter has no effect in conditional_likelihood and in OccBin's inversion filter

- **Dynare 7.2** (estimation/dsge_conditional_likelihood_1.m, +occbin/IVF_posterior.m, estimation/dsge_var_likelihood.m): both solve for the shocks and take their density with the ordinary variances in every period: heteroskedastic_shocks are ignored without a message. The same with dsge_var.
- **JDyn by default**: takes each period's own covariance matrix of the shocks, also for the first period. A shock that is switched off in a period in which the likelihood has to solve for it gives an error. dsge_var with heteroskedastic_filter is refused: the DSGE-VAR takes the model's unconditional moments, which are those of constant variances. The smoothed shocks of the inversion filter do not depend on the variances.
- **Evidence**: test/test_het_bound_filters.jl: the conditional likelihood by hand; the Kalman filter from the known initial state, for both filters where no bound is reached; pydyn's numbers; Octave's numbers with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-initial-state-block-ignored"></a>
### `initial-state-block-ignored`: filter_initial_state has no effect in the nonlinear filters, the online sampler, conditional_likelihood and OccBin's inversion filter

- **Dynare 7.2** (estimation/non_linear_dsge_likelihood.m (`StateVectorMean`), estimation/online/online_auxiliary_filter.m, estimation/dsge_conditional_likelihood_1.m, +occbin/IVF_core.m, estimation/dsge_var_likelihood.m): the block is ignored without a message by all filters of order 2 and higher, by the online sampler at any order, by conditional_likelihood and by OccBin's inversion filter: they start as if it were not there. The same with dsge_var.
- **JDyn by default**: starts from the state that the block sets. It is the mean of the initial distribution, which keeps its covariance matrix. The second-order constant that the filters of order 2 and higher add to the steady state is not added to a stated value; states that the block does not name keep the mean that they have without it. conditional_likelihood and the inversion filter take the state as known exactly. dsge_var with the block is refused: it has no initial state.
- **Evidence**: test/test_rulings_30dec_midday.jl: the Kalman filter from the same state in a linear model, for every filter; Octave's numbers, which are the same with and without the block, with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-redux-occbin-updated-first-period"></a>
### `redux-occbin-updated-first-period`: smoother_redux with OccBin: updated values of zero in the first period

- **Dynare 7.2** (kalman/DsgeSmoother.m, lines 511 to 534 (`k>d+1`; `eehat` in the diffuse periods)): variables that are neither states nor observed and depend on lagged states only have the updated value zero (the steady state) in the first period; with the diffuse filter in all diffuse periods and the one after them. In the diffuse periods the other variables that are neither states nor observed lack the effect of the updated shocks.
- **JDyn by default**: gives the values that the smoother without smoother_redux has.
- **Evidence**: test/test_rulings_30dec_midday.jl: Octave's numbers without smoother_redux; Octave's numbers with it under replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-aoa-decomposition-first-year-dropped"></a>
### `aoa-decomposition-first-year-dropped`: plot_shock_decomposition(type=aoa): the first full year is left out

- **Dynare 7.2** (shock_decomposition/plot_shock_decomposition.m, lines 459 to 475 (`t0=t0+4-1`, `plot_init_date=initial_date+t0`)): without plot_init_date the annual figures and spreadsheets start with the second full year of the sample, also for levels: the comment in the code says that they start with the first.
- **JDyn by default**: starts with the first full year where the values are annual levels: options_.plot_shock_decomp.q2a with plot = 2, and variables that are annual in the model already (no q2a). Growth rates start with the second year, as in Dynare: they need the year before.
- **Evidence**: test/test_rulings_30dec_afternoon.jl: the smoothed values of the fourth quarters; Octave's years with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-decomposition-spreadsheet-names"></a>
### `decomposition-spreadsheet-names`: write_xls: the spreadsheets of type=qoq, yoy and aoa have the same name

- **Dynare 7.2** (shock_decomposition/WriteShockDecomp2Excel.m (it looks for `opts_decomp.fig_mode`, which plot_shock_decomposition.m does not set)): the figures of plot_shock_decomposition have the type in their file names, the spreadsheets do not: each type overwrites the file of the one before.
- **JDyn by default**: puts the type into the name, as in those of the figures: <model>_shock_decomposition_aoa.xlsx.
- **Evidence**: test/test_rulings_30dec_afternoon.jl: one file for each type; one file with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-lik-init-4-predicted-twice"></a>
### `occbin-lik-init-4-predicted-twice`: OccBin with lik_init=4: the first period's covariance matrix is predicted twice

- **Dynare 7.2** (estimation/dsge_likelihood.m and estimation/DsgeSmoother.m (`Pstar` of case 4); kalman/likelihood/missing_observations_kalman_filter.m (`P00 = Pinit`)): lik_init=4 starts from the fixed point of the Kalman filter, the covariance matrix of the prediction for period 1. With first_period_occbin_update = 1 (the default) OccBin's likelihood takes it for that of period 0 and predicts period 1 from it; so does OccBin's smoother, whatever its first_period_occbin_update.
- **JDyn by default**: starts period 0 from the updated covariance matrix of the fixed point, from which the prediction is the fixed point again. Where no constraint binds the likelihood is that of the Kalman filter, and the smoothed values are those of the ordinary smoother.
- **Evidence**: test/test_rulings_30dec_afternoon.jl: the Kalman filter without a binding constraint; with one that binds in period 1, the likelihood after 300 periods at the steady state; Octave's numbers with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-smoothed-initial-state-lik-init-4"></a>
### `smoothed-initial-state-lik-init-4`: Smoother with lik_init=4: the initial state is smoothed with the covariance matrix of the prediction for period 1

- **Dynare 7.2** (estimation/smoother/DsgeSmoother.m, missing_DiffuseKalmanSmootherH1_Z.m, missing_DiffuseKalmanSmootherH3_Z.m): with lik_init=4 the smoother starts from the fixed point of the Kalman filter, the covariance matrix of a prediction, and takes it for that of the state of period 0 when it smooths this state: oo_.Smoother.Init_State, Init_State_Vector, Init_State_uncertainty and the same fields of oo_.occbin.linear_smoother are wrong (0.890 where the mean given the data is 0.271), and with `smoother_redux` the variables rebuilt from the lagged states in period 1.
- **JDyn by default**: takes the covariance matrix after the update with the data of its period. lik_init 2 and 5 are as in Dynare.
- **Evidence**: test/test_smoothed_initial_state.jl: the joint normal distribution of states and data; Octave's numbers with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-mom-gmm-calibrated-measurement-error"></a>
### `mom-gmm-calibrated-measurement-error`: method_of_moments(mom_method=GMM) leaves out calibrated measurement errors

- **Dynare 7.2** (+mom/objective_function.m): `shocks; var y; stderr 0.3; end;` with y observed: SMM adds the measurement error to its simulation, GMM computes the moments of the model without it and says nothing, so that the shocks of the model have to explain the noise.
- **JDyn by default**: adds the variances and covariances of the calibrated errors (M_.H) to the contemporaneous second moments of the observed variables.
- **Evidence**: test/test_audit2_b.jl (both settings). Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-conditional-likelihood-drops-bound"></a>
### `occbin-conditional-likelihood-drops-bound`: estimation(conditional_likelihood) with occbin_constraints: the likelihood is that of the model without the constraint

- **Dynare 7.2** (estimation/dynare_estimation_1.m, dsge_conditional_likelihood_1.m): dynare_estimation_1.m takes dsge_conditional_likelihood_1, which knows no constraint, and says nothing; with the inversion filter it ignores conditional_likelihood instead.
- **JDyn by default**: stops and says how to get either likelihood. With `options_.occbin.likelihood.status = false`, the linear likelihood on request, it runs.
- **Evidence**: test/test_audit2_b.jl (both settings). Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-dsge-var-drops-bound"></a>
### `occbin-dsge-var-drops-bound`: estimation(dsge_var) with occbin_constraints: the likelihood has no constraint

- **Dynare 7.2** (estimation/dynare_estimation_1.m, dsge_var_likelihood.m): the DSGE-VAR takes the moments of the model without the constraint, and nothing says so.
- **JDyn by default**: stops and says how to get either likelihood.
- **Evidence**: test/test_audit2_b.jl (both settings). Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ident-lik-init5-initial-covariance-derivative"></a>
### `ident-lik-init5-initial-covariance-derivative`: identification with lik_init=5: the derivative of the initial covariance matrix is taken as zero

- **Dynare 7.2** (estimation/dsge_likelihood.m (compute_analytic_derivation_info)): compute_analytic_derivation_info differentiates the initial covariance for lik_init=1 only. With lik_init=5 its stationary block is the Lyapunov solution of the stationary states, which moves with the parameters: the asymptotic Hessian, and so the strength of identification, is wrong (up to 0.3 % in the example).
- **JDyn by default**: differentiates the stationary block; the block of the unit roots (Harvey_scale_factor) is constant.
- **Evidence**: test/test_audit2_b.jl: a model without unit roots gives the numbers of lik_init=1; Octave's with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-var-expectation-parameter-index"></a>
### `var-expectation-parameter-index`: var_expectation_model: a parameter in `expression` enters as its number in M_.params

- **Dynare 7.2** (+var_expectation/update_parameters.m): `expression = w*x+2*y`: the weight of x is the position of w among the parameters (5), not its value.
- **JDyn by default**: the constant times the value of the parameter.
- **Evidence**: test/test_audit2_b.jl: against the companion matrix; Octave's numbers with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-gsa-negative-unstable-roots"></a>
### `gsa-negative-unstable-roots`: sensitivity: draws with two or more negative unstable roots count as indeterminate

- **Dynare 7.2** (+gsa/stability_mapping.m:295,316): stability_mapping.m sorts the eigenvalues by value, so that a root of -3 comes before the stable ones, and then takes the modulus of the (number of states + 1)-th: an explosive draw is reported as indeterminate.
- **JDyn by default**: sorts by modulus, infinite roots last.
- **Evidence**: test/test_audit2_b.jl: Octave's counts with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ols-constant-rounded"></a>
### `ols-constant-rounded`: dyn_ols, sur, olsgibbs, surgibbs and pooled_ols: a constant that multiplies a variable is rounded to five significant digits

- **Dynare 7.2** (ols/parse_ols_style_equation.m:120,270,278, preprocessor/src/ExprNode.cc): in `(0.123456789-a)*x` parse_ols_style_equation.m names the column of the constant with num2str and reads the value from the name: 0.12346. The preprocessor's syntax tree already has six digits only.
- **JDyn by default**: keeps all digits.
- **Evidence**: test/test_audit2_b.jl (both settings). Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-probability2-one-variable"></a>
### `probability2-one-variable`: Nonlinear filters: with one observed variable (or one state in `gf`) the densities of all particles are added up

- **Dynare 7.2** (nonlinear-filters/probability2.m): probability2.m sums along the first dimension that is not one. With one variable the matrix of particles is a row, and every particle gets the density of all of them together: filters `gf`, `gmf` and `nlkf` with one observed variable, and `gf` with one state.
- **JDyn by default**: sums over the variables.
- **Evidence**: test/test_audit2_b.jl: Octave's likelihoods with replicate_dynare_bugs. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-ident-one-parameter-first-row"></a>
### `ident-one-parameter-first-row`: identification with one identified parameter keeps the first element of the reduced form only

- **Dynare 7.2** (+identification/analysis.m:336,371): analysis.m sums the columns of a matrix with one row for each identified parameter; with one parameter `sum` runs along the row. The _identif.mat file then holds the first element with a derivative instead of all of them.
- **JDyn by default**: one number for each element.
- **Evidence**: test/test_audit2_b.jl (both settings). Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-curb-retrench-rounding"></a>
### `occbin-curb-retrench-rounding`: OccBin with simul_curb_retrench: a multiplier of rounding size decides whether a period is released

- **Dynare 7.2** (+occbin/solve_one_constraint.m:230, solve_two_constraints.m:256,260): with `curb_retrench` the last period that violates its regime is released only if a period with a slack constraint comes after the last binding one; a slack period with a multiplier of -1e-18 does not count as one, and the solver then ends without convergence.
- **JDyn by default**: releases the last period that violates its regime.
- **Evidence**: test/test_audit2_b.jl. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-decomposition-forecast-stops"></a>
### `occbin-decomposition-forecast-stops`: occbin.shock_decomposition with forecast periods stops

- **Dynare 7.2** (+occbin/shock_decomposition.m): with `options_.occbin.shock_decomp.nfrcst` above 0 the smoothed variables are read beyond the end of the sample: "out of bound".
- **JDyn by default**: adds the forecast without shocks from the last smoothed state, with the regimes of OccBin's solution.
- **Evidence**: test/test_audit2_b.jl. Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-date-unary-shift-changes-operand"></a>
### `date-unary-shift-changes-operand`: `+d` and `-d` of a date also move `d` itself

- **Dynare 7.2** (dseries/src/@dates/uplus.m, uminus.m): the files uplus.m and uminus.m change the object they get, and everything that holds the same object: after `x = +d`, `d` is a period later too, and `+a.dates` moves the series `a`.
- **JDyn by default**: returns the shifted date and leaves `d` as it is.
- **Evidence**: test/test_rulings_31dec.jl (Octave's results for more than 100 lines of code). Jacob's ruling, 31 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-dseries-assignment-renames-source"></a>
### `dseries-assignment-renames-source`: `ds{'v'} = c` and `ds.v = c` also rename the series `c`

- **Dynare 7.2** (dseries/src/@dseries/subsasgn.m): subsasgn.m gives the name (and TeX name) `v` to the series on the right-hand side itself.
- **JDyn by default**: leaves `c` as it is.
- **Evidence**: test/test_rulings_31dec.jl (Octave's results). Jacob's ruling, 31 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-window-cuts-guess"></a>
### `occbin-window-cuts-guess`: occbin.solver: a guess of the regimes that is longer than the window stops the run

- **Dynare 7.2** (+occbin/solve_one_constraint.m, solve_two_constraints.m): with `init_regime` ending after `check_ahead_periods`, the guess is cut one period before its end; the constraint then seems to bind at the end of the window, and the solver stops with error 312 although the solution exists.
- **JDyn by default**: lengthens the window to the end of the guess.
- **Evidence**: test/test_rulings_31dec.jl (both settings). Jacob's ruling, 31 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-forecast-row-cell"></a>
### `occbin-forecast-row-cell`: occbin.forecast: of a row of shock paths only the first is used

- **Dynare 7.2** (+occbin/forecast.m): `SHOCKS0 = {{'er',[..]},{'ey',[..]}}`: forecast.m counts the rows of the cell array, one, and leaves the other shocks out without a message. A column, with `;`, is read in full.
- **JDyn by default**: uses every shock.
- **Evidence**: test/test_audit2_b.jl (both settings). Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

<a id="dynare-bug-occbin-forecast-zero-variance-path"></a>
### `occbin-forecast-zero-variance-path`: occbin.forecast with replic > 0 drops the path of a shock with variance zero

- **Dynare 7.2** (+occbin/forecast.m): the draws are added to the paths of the shocks that have a variance, and only these are simulated: the SHOCKS0 path of another shock has no effect.
- **JDyn by default**: keeps the path.
- **Evidence**: test/test_audit2_b.jl (both settings). Jacob's ruling, 30 December 2026.
- **Switch**: `replicate_dynare_bugs=true` reproduces Dynare; `false` (the default) corrects it.

### Where Dynare 7.2 stops and JDyn runs

Dynare 7.2 stops with an error on these valid inputs. JDyn runs them, with either setting of `replicate_dynare_bugs` where the table says nothing else.

| Id | What Dynare does | Where |
|---|---|---|
| `order-1-after-order-2` | `estimation(order=1)` after an estimation at order 2 or 3 in the same file: options_.particle.status is never switched off again, so dynare_estimation_1.m calls the nonlinear filter with the decision rules of order 1 and stops ("structure has no member 'ghs2'"). JDyn runs the Kalman filter and says so; with `replicate_dynare_bugs=true` it stops as Dynare does. | estimation/dynare_estimation_1.m |
| `particle-zero-variance-shock` | estimation with the `sis` particle filter when a shock has no variance: the filter calls chol on the covariance matrix of all shocks, and Dynare stops with an error. JDyn accepts it. | nonlinear-filters/sequential_importance_particle_filter.m |
| `ident-one-endogenous` | `identification` of a model with one endogenous variable stops. | +identification/analysis.m, run.m |
| `ident-prior-mc-one-row-stop` | `identification(prior_mc=...)` of such a model stops at a second place, where one non-zero row of derivatives is stored. | +identification/run.m |
| `allow-nonfinite-after-failed-step` | `perfect_foresight_solver` with `options_.simul.allow_nonfinite_values` and a Newton step that gives NaN or Inf (without `noprint`): sim1.m hands display_critical_variables the step with periods in rows, and Dynare stops with "endo_names(4): out of bound 3". | perfect-foresight-models/sim1.m:169, display_critical_variables.m |
| `forecast-missing-state-var` | `forecast` at order 1 after a `stoch_simul` with k_order_solver or aim_solver: these solvers leave no oo_.dr.state_var, and the forecast stops with "structure has no member 'state_var'". | +forecasts/stochastic_classical.m:66 |
| `forecast-linear-order2` | `forecast` after a `stoch_simul` without order=1 in a `model(linear)`, or in a model whose equations are all linear: stoch_simul solves at order 1 but options_.order is 2 again afterwards, and the forecast stops with "structure has no member 'ghs2'". | stochastic_solver/stoch_simul.m, +forecasts/stochastic_classical.m:58, stochastic_solver/simult_.m:81 |
| `cvd-nonstationary-only` | `stoch_simul` with conditional_variance_decomposition when all the variables listed are non-stationary (without `noprint`): "'ME_present' undefined", because the variable is only set when there is a stationary one. | moments/disp_th_moments.m:97,120 |
| `shock-decomposition-first-order2` | `shock_decomposition` before any command that sets order=1, in a nonlinear model that is purely backward or purely forward: the solution is computed at the default order 2 and stops with "2nd and 3rd order approximation not implemented for purely backward models" (forward models). | shock_decomposition/shock_decomposition.m, stochastic_solver/stochastic_solvers.m:64-71,236 |
| `smoother-uncertainty-corr-me` | smoother with correlated measurement errors and the univariate filter (kalman_algo=2, or after a singularity) together with smoothed_state_uncertainty or smoother_redux: the period-0 state and its covariance keep the added error states, and Dynare stops with "=: nonconformant arguments (op1 is 6x6, op2 is 8x8)". | kalman/DsgeSmoother.m:701, estimation/store_smoother_results.m:265 |
| `osr-analytic-no-hessian` | `osr(order=1, analytic_derivation)` in a nonlinear model: the preprocessor writes no second derivatives, and Dynare stops with "feval: function '<fname>.dynamic_g2' not found". | preprocessor/src/ModFile.cc:1051-1069, +identification/get_perturbation_params_derivs.m:547 |
| `discretionary-varexo-det` | `discretionary_policy` in a model with varexo_det: oo_.dr.ghu has a column for each deterministic variable too, and the moments stop with "=: nonconformant arguments (op1 is 1x2, op2 is 1x3)". | discretionary_policy/discretionary_policy_1.m, moments/th_autocovariances.m:93 |
| `dseries-insert-at-end-stops` | `insert` of a dseries after the last variable stops when the new variable has no operation history or an unset tag, and runs otherwise. JDyn inserts it. | dseries/src/utilities/insert/insert_object_in_a_one_dimensional_cell_array.m, @dseries/insert.m |
| `check-after-order3` | `check` after `stoch_simul` with `k_order_solver` or order 3 stops with "structure has no member 'eigval'": the k-order solver stores no eigenvalues | check.m, k_order_pert.m |
| `steady-after-loglinear` | `steady` after `stoch_simul(loglinear)` starts from the logged steady state and may stop with "Impossible to find the steady state" | steady.m, stoch_simul.m |
| `initval-file-nobs-caller` | `initval_file(nobs=...)` always stops: histvalf_initvalf.m tests the caller 'INITVAL', the driver passes 'INITVALF' | histvalf_initvalf.m, NumericalInitialization.cc |
| `occbin-inversion-smoother-ml` | `estimation(smoother)` with OccBin's inversion filter and parameters without priors stops with "prior_bounds: unknown distribution shape (index 1, type 0)" | dynare_estimation_1.m, prior_bounds.m |
| `ppf-two-constraints-stop` | OccBin's particle filter with two constraints stops: state_importance_sampling.m sorts the particles by regime with misplaced arguments (`ismember(.., .., 2)`). With replicate_dynare_bugs JDyn stops too. | +occbin/+ppf/state_importance_sampling.m |
| `ppf-diagnostics-never-stop` | OccBin's particle filter with `options_.occbin.filter.particle.diagnostics.status`: the particles are not switched off once the data determine the state, and the next period stops. With replicate_dynare_bugs JDyn stops too. | +occbin/+ppf/engine.m |
| `ppf-no-state-uncertainty-stops` | OccBin's particle filter stops when the state of the period before is known exactly (qmc_sequence: "First input (dimension) has to be a positive integer"). With replicate_dynare_bugs JDyn stops too. | +occbin/+ppf/state_importance_sampling.m, qmc_scrambled.m |
| `ppf-first-period-update` | OccBin's particle filter with `options_.occbin.likelihood.first_period_occbin_update` above 1 stops with "'StateVector' undefined"; the filter can start from the mean and variance of that period. With replicate_dynare_bugs JDyn stops too. | kalman/likelihood/missing_observations_kalman_filter.m |
| `dsmh-no-subsample` | `posterior_sampling_method = 'dsmh'` with bayesian_irf, moments_varendo, or a smoother or forecast over fewer draws than particles stops with "'pdraws' undefined". With replicate_dynare_bugs JDyn stops too. | estimation/get_posterior_subsample.m, posterior_analysis.m |
| `hssmc-posterior-function-stops` | `posterior_function` after `hssmc` or `dsmh` stops: it looks for Metropolis-Hastings files. With replicate_dynare_bugs JDyn stops too. | estimation/execute_prior_posterior_function.m |
| `slice-modes-rotated-initial-states` | The slice sampler with several modes and `draw_init_state_with_rotated_slice` stops: the call that draws the initial states moves along the differences between the modes. With replicate_dynare_bugs JDyn stops too. | estimation/slice_sampler.m, rotated_slice_sampler.m |
| `ident-leftover-filter-options` | `identification` after an estimation (or an `options_` line) that set diffuse_filter, fast_kalman_filter or heteroskedastic_filter stops, although the statement does not name them. JDyn ignores such a setting and says so once; written in the statement the option acts as in Dynare. | +identification/run.m, estimation/dynare_estimation_init.m |
| `ident-prior-mc-unnormalised` | `identification(prior_mc>1, normalize_jacobians=0)` stops with "'ind_dMINIMAL' undefined" or "'ind_dSPECTRUM' undefined". JDyn takes the rows of each draw, as at a single point. | +identification/analysis.m |

### Refused, or done as Dynare does, with no choice

| Id | Dynare 7.2 | JDyn, in both settings | Where |
|---|---|---|---|
| `korder-fortran-memory-leak` | `local_state_space_iteration_3`, `local_state_space_iteration_k`, `k_order_simul`, `k_order_mean` and `folded_to_unfolded_dr` allocate tensors through pointers and never free them: every call (a likelihood evaluation of a nonlinear filter at order 3 or more makes one per period) leaves the memory behind. | frees them at the end of each call (deps/korder/free_tensors.patch, applied by build_mex.sh); the numbers are bit for bit the same | mex/sources/local_state_space_iterations, k_order_simul, k_order_mean, folded_to_unfolded_dr, libkordersim/simulation.f08 |
| `occbin-decomposition-reloads-datafile` | `occbin.shock_decomposition` loads the data file again, for a variable `T` (`load(options_.datafile, 'T')`), and stops unless it is a .mat file given with its extension. | works from the smoother's results and does not read the file. | +occbin/shock_decomposition.m:105 |
| `occbin-conditional-forecast-estimated-parameters` | `conditional_forecast` at estimated parameters (`parameter_set=posterior_mode`) of a model with `occbin_constraints`: the smoother is called without the regimes it needs, and stops with an index out of bound. | runs, with the linear model as at the calibration, and says so. | conditional_forecasts/run.m |
| `occbin-forecast-partial-shocks` | `occbin.forecast` with `replic = 0` after `shocks(surprise)` for only some of the model's shocks: forecast.m passes the paths of all shocks to a solver that expects those few (`options_.occbin.simul.exo_pos`), which stops with a size mismatch. | goes on with all shocks of the model, and says so. (Until 30 December 2026: the bug `occbin-forecast-exo-pos`.) | +occbin/forecast.m, +occbin/setup.m |
| `occbin-squeeze-needs-q2a` | `occbin.squeeze_shock_decomposition` reads `options_.plot_shock_decomp.q2a`, which nothing sets, and stops; with `q2a` as a struct it stops for a cell list of names. | runs without `q2a`, and with it. | +occbin/squeeze_shock_decomposition.m |
| `tune-jscale-student` | `mh_tune_jscale` with `options_.posterior_sampler_options.rwmh.proposal_distribution = 'rand_multivariate_student'` set by a MATLAB line: calibrate_mh_scale_parameter.m compares the two names with `==` and stops with "nonconformant arguments (op1 is 1x25, op2 is 1x24)". With the proposal set by `posterior_sampler_options=(...)` it runs, tuning the scale with the Gaussian proposal. | as Dynare: refuses the MATLAB line with mh_tune_jscale; with the estimation option it tunes with the Gaussian proposal and warns | estimation/calibrate_mh_scale_parameter.m:75-78 |
| `analytic-derivation-lik-init-4` | `analytic_derivation` with `lik_init=4`: the score leaves out the derivative of the initial covariance, the solution of the Riccati equation. | refused, with a message that says why. | estimation/dsge_likelihood.m |
| `extended-path-lmmcp-option` | `extended_path(order>0, lmmcp)` ignores `lmmcp`: the complementarity conditions are not imposed. | the same, with a warning that names `options_.ep.solve_algo = 10`, which does impose them. | ep/solve_stochastic_perfect_foresight_model_0.m, ep/extended_path_initialization.m |
| `pkf-cycle-two-states` | OccBin's piecewise Kalman filter and smoother after a regime search that cycles (a periodic solution): the filtered state is that of the solver run made before the last update, the covariance and the likelihood are those of the last update. | noted, not corrected: the same, with a warning; `filter.periodic_solution_state = 'last_update'` (JDyn's option, off by default) takes state and prediction from the last update, and `filter.periodic_solution = false` rejects such parameter vectors (docs/OCCBIN_ESTIMATION.md). | +occbin/kalman_update_algo_1.m, kalman_update_algo_3.m |
| `csv-empty-cells-octave` | under Octave, load_csv_file_data.m reads the numbers of a .csv file with `csvread`, which gives 0 for an empty cell, without a message: missing observations become observations of zero. | reads empty cells as missing in every mode, so there is nothing to switch. For Dynare, write `NaN` in the empty cells. | dseries/src/read/load_csv_file_data.m |
| `occbin-irf-negative-only` | `occbin.irf` stores no response when `options_.occbin.irf.shocksigns` lacks `'pos'` (`{'neg'}` returns nothing). | the same, with a warning. | +occbin/irf.m |
| `ident-prior-range-unbounded-prior` | `identification(prior_range=1)` with a prior whose third or fourth parameter is infinite (gamma, inverse gamma, Weibull or normal, unless they are given) never ends: the uniform draws between p3 and p4 are never inside the bounds. | stops at once, names the parameters and says how to cure it. | distributions/dprior.m, +identification/run.m |

## Tests

`julia --project=. test/runtests.jl` (about 4 minutes). The references are pydyn's (Dynare 7.2 run under
Octave): set `JDYN_REF` to pydyn's `reference/` folder, `JDYN_DYNARE_SRC` to the Dynare 7.2 source tree
(its `examples/` and `tests/` are used) and `DYNARE_PREPROCESSOR` to the preprocessor.

## Performance: compiled models are reused within a session

The preprocessor's Julia output (residuals and derivatives) is compiled on its first call, which is most of the time of a repeated
`dynare()` call of a small model. JDyn keeps the compiled code of the last 32 models of the session, keyed by the generated text
(the Julia files, and in Octave mode the model's MATLAB files that are translated) and the mode, and reuses it when a later `dynare()`
call produces the same text: a re-run of a file, or a loop that changes only parameter values, calibration or options. Parameters,
steady state, options and every other input stay per run, so results are the same bit for bit with or without the cache. An edited
model gives other generated text and misses; MATLAB helper functions and steady-state files are read at run time as before, and a model
with external functions is not cached. The number is a setting: `JDYN_MODEL_CACHE=<n>` (read when JDyn is loaded) or
`JDyn.set_model_cache_size!(n)` (a smaller value evicts down to it); `0` turns the cache off. `JDyn.release!()` empties it
(`JDyn.clear_model_cache!()` alone), and `JDyn.model_cache_info()` reports its size, entries, hits and misses. Details and measurements:
`docs/RUNTIME_PERF.md`.

## Memory

Julia never frees compiled code, so a process that touches many features grows: a fresh `using JDyn` is about 0.5 GB resident
(0.3 GB of it the file-backed package image), the first `dynare()` of a model adds 0.1-0.25 GB, each further model about 10 MB,
and the whole test suite in one process reached 3.5 GB. Two things are on by default and cost nothing measurable:
a dropped workspace (and its model) is garbage collected (the generated code of the last 32 models stays, for reuse: see "Performance" above), and `dynare()` returns freed heap pages to the
operating system (`malloc_trim`, glibc) when it finishes.

Julia's *full* garbage collections walk every object of the loaded packages, 0.3 to 0.6 seconds each time with JDyn loaded, and by its own rule
Julia ran them every few collections: up to half of the time of a run. JDyn lets them wait until the memory in use has grown by 500 MB since the last one
(or a sixteenth of the machine's memory, if that is less); ordinary collections are unchanged. `JDYN_FULL_GC_MB=<n>` (read when JDyn is
loaded) or `JDyn.set_full_gc_growth!(n)` sets another amount, `0` gives back Julia's own rule, and with `--heap-size-hint` JDyn leaves
the collector alone (the first likelihood of the session warns: with that flag garbage collection can take a third of an estimation's time). Results do not depend on it.

For a long loop over many models:

```julia
JDyn.release!()                          # between batches: forget the current workspace and the solver caches, GC, trim
```

The test suite runs in a few child processes in turn (a child stops after the file that takes it above `JDYN_TEST_RECYCLE_MB`,
default 1500; `0` keeps one process), which bounds its peak at about 2.1 GB instead of 3.5 GB at the price of about 30% more
wall time. Numbers and the options that were measured and rejected are in `docs/MEMSAVE.md`.

## Build time and the development loop

`JDynCore/src/` holds the code; an edit there rebuilds JDynCore, JDynWarm and JDyn. `JDYN_PRECOMPILE_WORKLOAD` (read when the images are
built) chooses how much is compiled at install:

| level | compiled | install (slow 2-core machine) | first `dynare()` of a session |
|---|---|---|---|
| `none` | nothing | under a minute | about 2 minutes |
| `order1` | load, steady state, order-1 solution, IRFs and simulation | about 4.5 minutes | 10 to 70 s |
| `estimation` (default) | what a corpus of Dynare's test files needs across all features | about 14 minutes | 1 to 10 s |
| `full` | also what only one or two of those files needed | longer; about 4 GB of memory | as the default, more evenly |

Set it before installing or updating, e.g. `ENV["JDYN_PRECOMPILE_WORKLOAD"] = "order1"`. Loading Plots.jl makes Julia discard part of the compiled code; the
extension therefore compiles it once more at the first `using Plots` after an installation (once 5 minutes and 3.4 GB of memory, at the levels `estimation` and `full`).
Without that the first commands of a session with Plots take 15 to 40 s (`docs/RUNTIME_PERF.md`, "Figures"). The lists of compiled methods and how to make them
again are described in `tools/precompile/README.md`. For development use `none` plus the Revise runner, which keeps
one Julia session and picks edits up without recompiling; see "Development loop" in `docs/BUILD_PERF.md`.

## Licence

GPL v3 (see `LICENSE`). Parts are derived from Dynare 7.2 and from pydyn; see [NOTICE.md](NOTICE.md).

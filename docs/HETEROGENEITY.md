# Heterogeneous agents (`heterogeneity_dimension`, `heterogeneity_solve`, ...)

`JDynCore/src/heterogeneity*.jl`, a port of Dynare 7.2's `matlab/+heterogeneity` and the Fortran programs behind it
(`mex/sources/heterogeneity`), taken from pydyn (`pydyn/heterogeneity/`). Nothing has to be built.

The method is that of Auclert, Bardóczy, Rognlie and Straub (2021), "Using the Sequence-Space Jacobian to Solve and Estimate
Heterogeneous-Agent Models": the steady state with its policies and its distribution on grids, then the linear response of the economy
to news about the aggregates over a finite horizon.

## Use

```
heterogeneity_dimension households;
var(heterogeneity=households) c a;
varexo(heterogeneity=households) e;
var Y r w K;
varexo Z;
parameters L alpha beta delta eis Z_ss;

model(heterogeneity=households);
    c^(-1/eis) - beta*(1+r(+1))*c(+1)^(-1/eis) = 0 ⟂ a >= 0;
    (1+r)*a(-1) + w*e - c - a;
end;

model;
    (Z_ss+Z)*K(-1)^alpha*L^(1-alpha) - Y;
    alpha*(Z_ss+Z)*(K(-1)/L)^(alpha-1) - delta - r;
    (1-alpha)*(Z_ss+Z)*(K(-1)/L)^alpha - w;
    K - SUM(a);
end;

shocks; var Z; stderr 0.01; end;

heterogeneity_compute_steady_state(filename=guess);      // or heterogeneity_load_steady_state(filename=ss)
heterogeneity_solve(truncation_horizon=300);
heterogeneity_simulate(irf=40, periods=200) Y K r;
```

`guess.mat` holds the structure `steady_state` of Dynare's manual: grids, starting policies, the process of the individual shocks,
aggregates, parameters and, in `free_parameters`, those to be calibrated. MATLAB lines of the file can build it (`rouwenhorst`,
`logspace`, `kron`) and hand it over with `variable=`.

Run the file with `dynare("ks.mod")`. The four commands belong to `dynare`; `JDyn.load` reads such a file but does not run them. The
results are where Dynare puts them: `oo_.heterogeneity.steady_state`, `.dr.G.<variable>.<shock>` (the response at date t to news about
date s), `.dr.J`, `.dr.J_ha`, `.dr.F`, `.dr.curlyYs`, `.dr.curlyDs`, `.mat`, `.indices`, `.sizes`; `oo_.irfs`, `oo_.endo_simul`,
`oo_.exo_simul`; `M_.heterogeneity`. With `periods` and `values` in the `shocks` block, `heterogeneity_simulate` computes the path after
a known sequence of shocks. Figures are JDyn's figure objects; `nograph` is obeyed.

In MATLAB lines `heterogeneity.load_steady_state`, `.compute_steady_state`, `.solve`, `.simulate`, `.simulate_irfs`,
`.simulate_stochastic_shocks`, `.simulate_news_shocks`, `.check_steady_state_input`, `.plot_irfs`, `.plot_simulation`, `rouwenhorst` and
`find_bracket_linear_weight` work with Dynare's arguments.

The preprocessor writes no Julia code for the agents' equations (with `language=julia` it stops after the JSON output), so JDyn runs it
a second time for MATLAB on the macro-expanded file and evaluates those functions as instruction tapes.

## Accuracy

Octave mode (`random=:octave, replicate_dynare_bugs=true` with `JDyn.set_octave_exact!(true)`) gives Dynare's results under Octave 8.4
bit for bit: `oo_.heterogeneity`, `oo_.irfs`, `oo_.endo_simul` on

- Dynare's tests `ks`, `ks_commands`, `ks_two_shocks`, `ks_steady_state`, `ks_steady_state_dense`, `hank_1a`, `hank_1a_steady_state`,
  `analytical_rbc`, `analytical_rbc_2capital`;
- its examples `krusell_smith_1998`, `krusell_smith_1998_steady_state`, `hank_one_asset_steady_state`;
- the 28 small cases of pydyn's `tests/heterogeneity_cases.py` (every option that changes numbers, and the messages of those that
  stop).

The printed text was compared on the 28 cases; it differs only in what Dynare prints from memory it never set (No. 2 below).

`test/test_heterogeneity.jl` runs a part of these against the references in `test/ref_heterogeneity`.

The default mode solves the pages and the stacked system with other factorisations; on the cases tested it agrees to 1e-9 (1e-8 for a
calibrated steady state).

## Speed

Seconds for `dynare(file)` on a whole file in the default mode, in a warm session (the best of the later of two or three runs), with
pydyn's default mode beside them, on a shared machine:

| File | JDyn | pydyn | Dynare, Octave 8.4 |
|---|---|---|---|
| `ks` (horizon 400) | 0.47 | 0.51 | 21 |
| `hank_1a` (3500 points, horizon 300) | 0.58 | 0.50 | 23 |
| `krusell_smith_1998` | 0.28 | 0.26 | 12 |
| `hank_one_asset` | 0.47 | 0.49 | 57 |
| `analytical_rbc_2capital` | 3.5 | 2.9 | |
| `ks_two_shocks` | 0.18 | 0.21 | |
| `ks_steady_state_dense` | 0.14 | 0.19 | |
| `hank_1a_steady_state` | 0.35 | 0.36 | |

Processor time, 30 December 2026. Before that day `ks` took 0.9, `hank_1a` 1.0 and `analytical_rbc_2capital` 10 seconds: a third of it went into writing the sparse matrices of
`oo_.heterogeneity` to the results file as full ones, a quarter into copies of the responses, and in the last file nearly all into MATLAB lines that build a matrix number by number.
The results file now holds sparse matrices, as Dynare's does. The first command of a session also compiles: see `docs/RUNTIME_PERF.md`. Octave mode repeats Dynare's
dense solution of the stacked system and needs more time and memory.

## What stops, and what differs

| Feature | What happens |
|---|---|
| estimation, moments, identification, `stoch_simul`, `perfect_foresight_solver`, `steady`, optimal policy in such a model | Dynare's preprocessor stops; so does JDyn |
| more than one dimension of heterogeneity | the preprocessor stops |
| `shock_paths`, shocks dated with dates, `histval`, `endval`, `initval_file` with `heterogeneity_simulate` | stops |
| the fourth argument of `heterogeneity.solve` (responses given by the caller, for Dynare's own tests) | stops |
| `drop` of `heterogeneity_simulate` | accepted with a warning: no code of Dynare reads it |
| `options_.heterogeneity.rouwenhorst.*` | a warning: no code of Dynare reads them |
| `shocks(heterogeneity=...)` | stored in `M_.heterogeneity.Sigma_e`; no command reads it, as in Dynare |
| a nested function in a `.m` file that uses a variable of the function around it | stops (nested functions that share nothing run, as Dynare's `test_check_steady_state.m` needs) |

A model with a lag of an aggregate variable in the agents' equations only stops in Dynare; JDyn solves it. To run the file in Dynare too, define an auxiliary
variable: `rl = r(-1);` in the aggregate model and `rl` in the agents' equations.

**Correlated shocks.** The response to a shock is that of `stoch_simul`: the column of the Cholesky factor, so it depends on the order of declaration.
`options_.irf_shock_alone = true;` (JDyn's and pydyn's own, off by default) gives each shock alone at its full standard deviation instead, whatever the order.

## Dynare bugs corrected

Each run that reaches one warns once; `replicate_dynare_bugs=true` gives Dynare's behaviour. Dynare's own test `ks_commands.mod` never sets its parameters, so
it stops here (`het-nan-residuals-pass`); in Dynare all its responses are NaN.

| Bug | Dynare 7.2 | JDyn |
|---|---|---|
| [`het-lagged-input-stops`](../README.md#dynare-bug-het-lagged-input-stops) | an aggregate variable with a lag in the agents' equations only stops `heterogeneity_solve` | solved |
| [`het-time-iteration-unconverged`](../README.md#dynare-bug-het-time-iteration-unconverged) | policies that have not converged are accepted; the report prints memory that was never set | stops |
| [`het-nan-residuals-pass`](../README.md#dynare-bug-het-nan-residuals-pass) | residuals that are NaN pass the check against `tolf` | stops |
| [`het-irf-correlated-shocks`](../README.md#dynare-bug-het-irf-correlated-shocks) | shocks correlated with the impulse stay at zero in the responses | as `stoch_simul` |
| [`het-news-last-shock-lost`](../README.md#dynare-bug-het-news-last-shock-lost) | in a model with a lead, a known sequence of shocks loses its last period | all periods |
| [`het-irf-shocks-in-simulation`](../README.md#dynare-bug-het-irf-shocks-in-simulation) | `irf_shocks` also removes the other shocks from the random path | all shocks |
| [`het-dr-j-overwritten`](../README.md#dynare-bug-het-dr-j-overwritten) | `oo_.heterogeneity.dr.J` keeps one date where a variable appears with several | every date (the warning comes when MATLAB lines read the field) |
| [`het-steady-state-operator`](../README.md#dynare-bug-het-steady-state-operator) | `STEADY_STATE()` in the aggregate equations stops the load | runs |
| [`het-d-grid-row`](../README.md#dynare-bug-het-d-grid-row) | grids given as rows stop the run when `d.grids` exists without that state | runs |
| [`het-top-of-grid-derivative`](../README.md#dynare-bug-het-top-of-grid-derivative) | with two states or more, the derivative with respect to a state chosen at the end of its grid is lost | computed |

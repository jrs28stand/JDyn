# Estimation with an occasionally binding constraint: settings that matter

For the piecewise Kalman filter and the simulation filters. JDyn's defaults are Dynare 7.2's.

## Setting the options

All of these have the same effect. A later one overrides an earlier one, and keywords come last:

```
occbin_setup(likelihood_check_ahead_periods=80);                        // the .mod file
options_.occbin.likelihood.brute_force_regime_guess = false;            // a MATLAB line in the .mod file
```
```julia
Estimation(m; occbin=Dict("likelihood_brute_force_regime_guess" => false))
```

`JDyn.load` followed by `Estimation(m)` reads the MATLAB lines too (from 25 December 2026; before, only `dynare()` did). Lines that `Estimation` does not use are
named in a warning.

## Piecewise Kalman filter

- **`likelihood_periodic_solution`** (off). Where the search for the regimes does not converge, the filter normally rejects the parameter vector. With this option it goes on
  with regimes that violate the constraint. The likelihood is then finite but can be thousands of log points too low. Dynare gives the same numbers: at six
  parameter vectors of a Smets-Wouters model with a lower bound that are rejected by default, both give -3,229 to -3,465. JDyn warns once.
  (Since 30 December 2026 the option and a finite `likelihood_max_check_ahead_periods` no longer cost speed: only the periods where guesses alternate or reach that limit use the
  slower of JDyn's two solvers.)
- **`likelihood_brute_force_regime_guess`** (on). The filter tries further regimes when its first guesses fail, and takes the best. That rescues parameter vectors, but
  it can leave isolated points whose likelihood is far above their neighbours', where a random-walk chain gets stuck. Without it such points are rejected.
- **`likelihood_check_ahead_periods`** (200). The longest spell at the bound that can be found. A smaller value is faster and changes the likelihood when the expected spells are longer.
- **`likelihood_max_kalman_iterations`** (10): regime updates per period.
- **`filter.periodic_solution`** (on) and **`filter.periodic_solution_state`** (`'dynare'`): see below.

## Regimes that the data cannot tell apart

In a period where only the policy rate is observed and it is at its bound, the likelihood does not depend on how long the bound will bind. If several regime sequences solve the
model (this happens when the relax condition lies above the bind condition, for example a bound that is left only 100 basis points above it), they have the same likelihood in
that period but leave different states, and the likelihood of later periods differs: 2 log points in one model, 47 in a small one. Dynare takes the candidate with the higher
likelihood, so with a tie the 15th digit decides. JDyn treats likelihoods that agree to 1e-9 (relative) as equal and keeps the first candidate, the one found from the
linear model's guess; Octave mode makes Dynare's comparison. The data hold no information about this choice: check results that hang on it (`test/test_regime_ties.jl`).

## Periodic solutions in the filter (`pkf-cycle-two-states`)

In each period the piecewise Kalman filter searches for a regime that fits the data and the state. Sometimes the search returns to a regime it has left: it cycles
(a periodic solution). With `filter.periodic_solution = true`, the default, Dynare and JDyn go on. Dynare then keeps as filtered state that of the solver run made
*before* the last update, with the covariance and likelihood of the last update. The next period predicts from the one and smooths from the other. Without data the
two change places every period, the expected spell at the bound jumps (for example 6, 7, 3, 5, 1, 3, 0, 1 instead of falling by one), and later periods can lose
many log points.

**Best avoid it.** Look at the parameters, the data in the named periods and the sample. `filter.periodic_solution = false` rejects such parameter vectors, as in the
paper behind the filter (Giovannini, Pfeiffer and Ratto 2021). Compare with `obc_filter = "particle"`.

**What JDyn does.** Dynare's numbers in both modes (noted, not corrected). Without `replicate_dynare_bugs` it says:

- once per model, at the first accepted period whose search cycled, which periods (by date where the data have dates);
- after a mode search and after chains (`posterior_mode`, `sample_posterior`, `sample_mcmc`, `sample_smc`, `dynare()`), at how many of the evaluated parameter vectors the
  search cycled, and whether the mode has such a period and where. A program reads `est.periodic_report`: `nothing`, or `(what, evaluated, cycled, mode_periods)`;
- with Dynare's OccBin particle filter, a warning of its own (no counts);
- where the parameter vector is the given one (`calib_smoother`, `smooth` without an estimation, `dynare()` with `mode_compute=0` and no chains), that this result has such periods.

`PKFResult.periodic_periods` and `OccbinSmootherResult.periodic_periods` hold the periods (from 1). `oo_` is as Dynare's.

**The option** `filter.periodic_solution_state`: `'dynare'` (default) or `'last_update'`, which takes the filtered state and the prediction for the next period from the last
update. In a .mod file `options_.occbin.filter.periodic_solution_state = 'last_update';` (`occbin_setup` has no such option); from Julia
`Estimation(m; occbin=Dict("filter.periodic_solution_state" => "last_update"))`. Refused with `replicate_dynare_bugs`. It acts on the piecewise Kalman filter, its
smoother and the updates inside Dynare's particle filter, not on the inversion filter or `obc_filter = "enkf"`/`"particle"`. Without a cycle it changes no bit.
It is not a proven correction: no theory covers a search that cycles, and no regime there agrees with the data. In pydyn's tests against a particle filter (one model,
simulated data) it is clearly nearer only when just the policy rate is observed for many periods; errors of up to 44 log points remain.

## Regime guesses whose decision rules explode (`max_rule_size`, 30 December 2026)

With a pegged interest rate the backward recursion for the rules can grow without limit when the guess is long. At some parameter vectors the search extends the spell further and further:
seconds and hundreds of megabytes for one evaluation, or a "solution" in which output falls by 1e9 percent. The search from such a guess now ends as soon as an entry of a rule passes the
limit, as one of the ordinary failures of OccBin's solver (code 314, JDyn's and pydyn's own).

| Where | Setting | Default |
|---|---|---|
| likelihood (piecewise Kalman filter, inversion filter, Dynare's particle filter `ppf`, ensemble filter with `obc_method = 'occbin'`) | `options_.occbin.likelihood.max_rule_size` | 1e10 |
| smoother | `options_.occbin.smoother.max_rule_size` | 1e10 |
| simulations, impulse responses, forecasts | `options_.occbin.simul.max_rule_size`, `simulate(ob, shocks; max_rule_size=...)` | 1e10 |

- The limit holds for the row of each variable, times the largest entry of its ordinary rule where that is above 1. So the units of a variable do not matter.
- `Inf`: no limit, as in Dynare. With `replicate_dynare_bugs = true` there is none.
- The filter tries its other guesses. If none works, the parameter vector is rejected: one failed evaluation among many in a mode search or a chain, with one warning per model; `last_info` of
  the estimation names the variable, the length of the spell and the setting.
- The methods with news shocks (`obc_method = 'news'`) have no such recursion and no limit.

## Simulation filters (`obc_filter = "enkf"` or `"particle"`)

- Which filter to use: [OBC_WHICH_FILTER.md](OBC_WHICH_FILTER.md).
- See [OBC_ENKF.md](OBC_ENKF.md) and [OBC_PARTICLE.md](OBC_PARTICLE.md). At order 1 neither needs the k-order library.
- **Many persistent states.** Both start from the model's unconditional distribution, which is very wide when roots are near one. Members far below the
  bound may have no solution, and the parameter vector is rejected above `max_failures` (5%). `obc_enkf_initial_scale` / `obc_pf_initial_scale` (0 to 1) start
  from a narrower distribution. This changes the assumption about the first period, so use one value throughout an estimation.
- **Particle filter.** The starting particles are chosen with the first period's data in view (`obc_pf_guided_start`, on). With 19 series and roots near one,
  versions before 25 December 2026 gave likelihoods 20 to 30 log points too low whatever the number of particles.
  A series that begins late or has a gap guides the particles while it is missing (`obc_pf_look_ahead`, on since 29 December 2026). `obc_pf_filters = 4` averages the
  likelihoods of four independent filters. See `docs/OBC_PARTICLE.md`.

## Other settings (26 December 2026)

These work as lines `options_.occbin.x = ...;` in the .mod file and as `occbin=Dict("x" => ...)`; each is checked against Octave.

| Setting | What it does |
|---|---|
| `likelihood.status = false` | The likelihood is the linear Kalman filter's; the smoother stays OccBin's |
| `filter.guess_regime`, `likelihood.init_regime_history`, `smoother.init_regime_history` | Where the search for the regimes starts |
| `likelihood.init_binding_indicator`, `smoother.init_binding_indicator` | The same as zeros and ones: one row more than periods, one column for each constraint; row t + 1 belongs to place t of the search. Dynare's smoother replaces its indicator by zeros unless `init_regime_history` is given too (bug `occbin-smoother-binding-indicator`) |
| `smoother.linear_smoother = false`, `smoother.store_results = false` | The linear smoother's results, or the regimes of every iteration, are not stored |
| `filter.particle.*`, `posterior_importance_sampling.*` | Dynare's particle filter: [OCCBIN_PPF.md](OCCBIN_PPF.md) |
| `plot_irf.*` with `occbin.plot_irfs`, `occbin.plot_regimes`, `occbin.make_chart`; `write_regimes.*` | Charts, and the spreadsheet of `occbin_write_regimes` |

- **`heteroskedastic_filter`** works in the likelihood and in the smoother. Before, JDyn ignored it with OccBin without a word: results of such runs change.
  Changed variances in the first period are used by the piecewise filter and smoother, in Dynare too, as long as `first_period_occbin_update` is 1 (the default). Where the filter
  starts with linear periods, and in the linear smoother that runs first, Dynare ignores them (bug `heteroskedastic-first-period`); JDyn does not.
  The likelihood of the inversion filter (with both solvers) takes each period's variances too; Dynare ignores them there without a message (bug `heteroskedastic-filter-ignored`).
  Its smoothed shocks do not depend on the variances. It stops if a shock is switched off in a period in which it has to solve for it, and if `heteroskedastic_shocks` gives a variance to
  a shock that has none in the `shocks` block. `obc_filter = 'enkf'` and `'particle'` use the changed variances as well; before 30 December 2026 they ignored them.
- **`filter_initial_state`**: the piecewise Kalman filter, Dynare's particle filter and the smoother start from the state of period 0 that the block sets. Dynare's likelihood
  starts from that state moved one period forward, and moves it again (bug `occbin-initial-state-moved-twice`): the faster the states return to normal, the larger the error. Its
  smoother is right. With a state of period 0 that is known exactly (`lik_init = 2`, `options_.Harvey_scale_factor = 0`) and `likelihood.use_updated_regime = 0` the same bug is there
  without the block, at the steady state; Dynare's other settings, also a later first update, are right. The inversion filter takes the block too, as a state known exactly; Dynare ignores it there without a message (bug
  `initial-state-block-ignored`). `obc_filter = 'enkf'` and `'particle'` take it as the mean of the starting distribution, which keeps its spread; at order 2 it is the stated value itself,
  without the second-order adjustment. States that the block does not name keep the mean that they have without it. The block cannot be combined with `obc_enkf_burnin` / `obc_pf_burnin`. Versions of JDyn before 30 December 2026 ignored the block with OccBin: run such estimations again.
- **`lik_init = 4` and `5`** (the steady state of the Riccati equation; a large variance for unit roots only) work with the piecewise Kalman filter and the smoother since 30 December 2026.
  `lik_init = 4` gives the covariance matrix of the prediction for period 1. Dynare's likelihood takes it for that of period 0 and predicts twice (bug
  `occbin-lik-init-4-predicted-twice`); JDyn starts period 0 from the updated matrix, so that the prediction is right, also when the bound binds in period 1. The smoother has the
  same correction.
- **The smoother** takes `observation_trends`, `filter_step_ahead`, `filter_covariance`, `smoothed_state_uncertainty`, `smoother_redux` and the diffuse filter.
  The variances of forecasts two and more periods ahead use each period's expected regime; Dynare takes the shocks' effects from the first of them (bug
  `occbin-k-step-variance-regimes`). With `heteroskedastic_filter` the shock variances of period t+1 hold for the whole horizon of a forecast made in t, as in Dynare: later changes of
  the variances are not used. With `smoother_redux` Dynare gives the updated value zero in period 1 to variables
  that depend on lagged states only (bug `redux-occbin-updated-first-period`). With `smoother_redux` Dynare leaves the variances of variables that are neither states nor observed at zero (bug `smoother-redux-zero-variances`).
- **After MCMC**, `smoother` gives the posterior distributions of all this and of the regimes (`oo_.Smoother.Occbin_Regime`, `Occbin_Realtime_Regime`: `duration` and `start`).
  With two constraints Dynare's `duration2` is a start (bug `occbin-posterior-duration2`), and where the smoother's regimes alternate it stores others than those of the smoothed series
  (bug `occbin-posterior-periodic-regimes`).
  With `smoothed_state_uncertainty` the initial state is drawn anew for each draw, as in Dynare. When the smoother fails from it, the mean is tried
  (Dynare forgets the steady state there: bug `occbin-mean-retry-without-steady-state`). `bayesian_irf` and `moments_varendo` stop, as in Dynare; `forecast` after MCMC is not there yet.
- **The inversion filter** has no k-step forecasts and no covariances: these options are switched off with a warning.

## Commands on the smoother's results, and options that exclude each other (30 December 2026)

- `oo_ = occbin.shock_decomposition(oo_, M_, options_, {'y'})` after `calib_smoother` or `estimation(smoother)`: `decomp`, `wdecomp` and `init_decomp` in `oo_.occbin.smoother`, `decomp` and `init_decomp` in
  `oo_.occbin.linear_smoother`. `options_.occbin.shock_decomp.nfrcst` adds periods without shocks after the sample (Dynare stops). In Julia: `occbin_shock_decomposition(m, res)`.
- `options_.occbin.irf.t0 = t` makes `occbin.irf` start from the smoothed state of period t, with the smoothed shocks of t + 1.
- `filter_decomposition` with `filter_step_ahead`: `oo_.FilteredVariablesShockDecomposition` uses the regimes of each period; not with the diffuse filter or `smoother_redux`.
- `conditional_likelihood` and `dsge_var` have no version with a constraint: the estimation stops. For the likelihood without the constraint set `options_.occbin.likelihood.status = false`.
- `irf_calibration` and `moment_calibration` act on the linear solution, as in Dynare.

## Versions

On `main` between the morning of 25 December 2026 (65fcd7b) and b701bc4, the piecewise Kalman filter gave wrong likelihoods when the regime search of a period cycled. Repeat
estimations with a bound that were run on those versions.

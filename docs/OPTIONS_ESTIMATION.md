# Estimation settings: what JDyn honours, and what it refuses

A setting works in both forms: as an option of the `estimation` statement (where Dynare has one) and as a line `options_.x = ...;` before it, with
`dynare("model.mod")` and with `Estimation(JDyn.load("model.mod"))`. A setting that JDyn does not honour stops the run; one that Dynare does not use
either is accepted with a message. The numbers were compared with Dynare 7.2 under Octave 8.4 (`test/test_options_estimation.jl`).

## Settings without an option of the statement

| `options_` line | Effect |
|---|---|
| `initialize_estimated_parameters_with_the_prior_mode = 1` | the search starts at the prior mode (at the mean where a prior has no mode) |
| `marginal_data_density.harmonic_mean.tolerance` | when the nine estimates of the modified harmonic mean agree (default 0.01) |
| `conditional_likelihood.order` | any value but 1 leaves the ordinary likelihood, as in Dynare; JDyn says so |
| `analytic_Hessian` | the value is checked; it changes no result, because Dynare chooses the Hessian itself |
| `simpsa.COOL_RATE`, `INITIAL_ACCEPTANCE_RATIO`, `MIN_COOLING_FACTOR`, `MAX_ITER_TEMP`, `_FIRST`, `_LAST`, `MAX_TIME` | settings of `mode_compute=10` |
| `DynareRandomStreams.seed` | the seed of the chains and samplers (the stream of `randn` in the file is not reseeded) |
| `use_calibration_initialization` | as `estimated_params_init(use_calibration)` |
| `endogenous_prior_restrictions.irf`, `.moment` | as the blocks `irf_calibration` and `moment_calibration`: a cell array with four columns |
| `dataset.*` | the fields of the `data` command; a line after the command replaces what the command gave |
| `particle.*` | the switches of the nonlinear filters. One line sets one switch: `...method.stratified = true` alone changes nothing while `kitagawa` (the default) is on, as in Dynare |
| `posterior_sampler_options.slice.mode_files` | the modes of the slice sampler's multimodal directions |

## Statement options

- `use_penalized_objective_for_hessian`: where a step of the numerical Hessian leaves the priors' support, the objective is its value at the mode plus
  a penalty, instead of infinite.
- `mh_init_scale` (deprecated in Dynare): the scale of the starting points itself, instead of `mh_init_scale_factor*mh_jscale`.
- `updated_covariance`: no effect in Dynare; accepted with a message.
- `model_comparison(marginal_density = laplace | modifiedharmonicmean) a(0.5) b(0.5);` the other models' results are read from
  `<model>/Output/<model>_results.mat`. From Julia: `model_comparison!(ws, ["a", "b"]; priors=[0.5, 0.5])`, or
  `model_comparison([lmd_a, lmd_b])` with the log marginal densities.
- `dsge_var` with `prefilter` (the sample and the initial conditions are demeaned together) and with `mode_compute=5`.
- After MCMC, `filter_covariance` and `options_.smoothed_state_uncertainty` give `oo_.FilterCovariance`, `oo_.Smoother.State_uncertainty` and
  `oo_.Smoother.Init_State_uncertainty`: mean, median, variance, deciles and equal-tailed bounds over the draws.
- `smoother_redux` after a diffuse phase, with correlated measurement errors, and with `heteroskedastic_filter`. The results are those without the option, except that the
  smoothed state of period 0 is left at the steady state for the variables that are neither states nor observed, as in Dynare. Dynare gives some of these variables no variances
  (bug `smoother-redux-zero-variances`), wrong updated values after a period without observations (`redux-updated-after-missing-period`), and takes the first period's shock
  variances throughout (`redux-heteroskedastic`). With an initial state (`filter_initial_state`, estimated initial states) those that depend on lagged states only are wrong in the
  first period in Dynare, because that state is left out (`redux-filter-initial-state`); JDyn uses it. The updated values of these variables are also wrong there when the state of period 0 is known
  exactly (`lik_init=2` with `options_.Harvey_scale_factor = 0`).
- `conditional_likelihood` with `heteroskedastic_filter`: each period's shocks have the variances of that period. Dynare ignores the changes there without a message (bug
  `heteroskedastic-filter-ignored`): estimate such models again. A shock that is switched off (variance zero) in a period after the presample gives an error, because this likelihood
  solves for all shocks. `dsge_var` with `heteroskedastic_filter` is refused: the DSGE-VAR takes the model's unconditional moments, which are those of constant variances.
- `filter_initial_state` with `conditional_likelihood`: the state that the block sets is the known state of period 0. Dynare ignores the block there, in all filters of order 2 and higher and
  in the online sampler, without a message (bug `initial-state-block-ignored`). `dsge_var` with the block is refused.
- `heteroskedastic_shocks` in the first period of the sample (period `first_obs`): the likelihood and the smoother use the changed variances for the first prediction. Dynare ignores
  them in the likelihood, and its smoothed shocks of that period can be impossible (bug `heteroskedastic-first-period`). Only samples that start with a changed variance are
  concerned, for example one that starts in the pandemic: estimate them again.
  With `lik_init=2` or `5` and a small `Harvey_scale_factor`, much smaller variances in the first period can make its covariance matrix invalid. Only then is the part of it that belongs to
  period 0 replaced by the nearest valid one, for the states and the observed variables on their own, so that likelihood and smoother agree.
- Slice sampler from Julia: `sample_mcmc(est; method="slice", mode=x)` starts at `x`; `cov` (or the Hessian of a `ModeResult`) gives the directions with `sampler_options="'rotated',1"` and, with
  a mode, the spread of the starting points of several chains. Before 30 December 2026 both were dropped without a word. Without a mode the chains start at the prior's mode (one chain) or at draws
  from the prior, as in Dynare. `dynare()` and `estimate` do as Dynare: the mode search is used with `slice_initialize_with_mode` only. `prior_trunc = 0` becomes `1e-10`, with Dynare's message.
  Several chains run side by side when Julia has threads (`julia -t 2`), now with estimated initial states too; the draws are the same.
- Slice sampler: `maximize`, `maximize_using_mh_bounds`, `mode_compute`, and `mode_files` with estimated initial states, also with `draw_init_state_with_rotated_slice`
  (Dynare stops there).
- Estimated initial states (`estimate_initial_states_endogenous_prior`): each iteration proposes a fixed number of draws from the smoother and accepts them so that they follow the
  posterior distribution; Dynare's draws are too narrow (bug `init-state-draw-no-proposal-density`). When a parameter moves the steady state, the initial states keep their
  deviations from it (bug `slice-initial-states-fixed-values`). When an exact relation ties states together and an estimated coefficient moves it (`w = k*y`), the step moves the states along
  the relation and keeps their position in units of their prior standard deviations: the posterior of such a coefficient was wrong before 30 December 2026, so run such chains again; with `loglinear` the rotated slice moves them in logs (bug `slice-loglinear-initial-states-in-levels`). Chains from earlier versions of JDyn have Dynare's draws: run them again.
- `mode_compute=6` starts from the Hessian of the mode file, or of the optimiser before it (`additional_optimizer_steps`).
- `moments_varendo` and `bayesian_irf` at order 3 with `pruning`, as at order 2.
- `forecast` with `varexo_det` and `loglinear`, after `stoch_simul` and after `estimation`: everything is in logs. Dynare leaves the effect of the
  deterministic shock in levels, and after `estimation` the steady state too (bug `loglinear-varexo-det-levels`; `replicate_dynare_bugs` gives its numbers).
- `forecast` with `heteroskedastic_filter` uses the standard deviations of the `shocks` block (or their estimates), not those that `heteroskedastic_shocks` sets for the last
  period, as in Dynare: a shock switched off there comes back. JDyn says so once.
- `posterior_sampling_method = 'hssmc'`, `'dsmh'` and `'dime_mcmc'`: the bounds of `estimated_params` do not cut the posterior, as the manual says (bug
  `smc-estimated-params-bounds`).
- After `hssmc` and `dsmh`, `smoother` gives distributions over the draws (`oo_.SmoothedVariables.Mean`, ...), as after Metropolis-Hastings. Dynare replaces them by
  one smoother at the posterior mean (bug `smc-smoother-overwritten`). `dsmh` can be sub-sampled (`sub_draws`, `bayesian_irf`, `moments_varendo`), and `posterior_function` works
  after both; Dynare stops. In the last stage of `hssmc` the log posteriors follow their particles (bug `hssmc-final-resampling-log-posterior`).
- `endogenous_prior`: settings for missing data, short samples and lags in [NONLINEAR_FILTERS.md](NONLINEAR_FILTERS.md#endogenous-prior). They hold for the Kalman filter too.

## Refused

| Setting | Why |
|---|---|
| `estimation(proposal_distribution=...)` | Dynare stops on the line it generates; use `posterior_sampler_options=('proposal_distribution',...)` |
| `options_.DynareRandomStreams.algo` | it would switch Octave to other generators |
| `options_.cmaes.Resume` | needs the state file of an interrupted search |
| `options_.saopt.maximizer_indicator`, `options_.solveopt.minimizer_indicator` | they turn the search round |
| `likelihood_base_value`, `prior_restrictions.*`, `steadystate_flag`, `nk`, `trend_coeffs`, `varobs_id` | internal values that Dynare sets itself |
| `smoother_redux` with `filter_decomposition`, or with a diffuse phase and correlated measurement errors | not ported |
| `smoother_redux` with `heteroskedastic_filter`, a diffuse phase and `replicate_dynare_bugs` | Dynare's wrong numbers are not ported there |
| slice: `maximize` with `mode_compute=5` and estimated initial states | give `'mode_compute',4` |

## Names given from Julia

A misspelt name is an error that names the known ones like it:

    julia> Estimation(m; mode_comput=4)
    ERROR: EstimationError: Estimation: unknown option 'mode_comput' (did you mean 'mode_compute' ...?)

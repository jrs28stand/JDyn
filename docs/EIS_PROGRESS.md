# EIS: `estimate_initial_states_endogenous_prior` ported as Dynare 7.2 runs it (agent "eis", 16 Dec)

Jacob's decision (16 Dec): port the option fully. Every combination that Dynare 7.2 runs with it runs in JDyn and is compared with
Octave; only what Dynare itself refuses (or what JDyn excludes project-wide) is refused, with Dynare's message.

## Step 1: the restrictions JDyn had (16 Dec, branch base 66b6a0a), classified from Dynare's code

Sources: matlab/estimation/{dynare_estimation_init, dynare_estimation_1, initial_estimation_checks, check_posterior_sampler_options,
posterior_sampler_initialization, posterior_sampler_iteration, slice_sampler, rotated_slice_sampler, draw_init_state_from_smoother,
set_init_state, get_init_state_prior, dsge_likelihood, rejection_objective_function}.m, kalman/set_Kalman_starting_values.m,
kalman/DsgeSmoother.m, kalman/likelihood/missing_observations_kalman_filter.m, +occbin/DSGE_smoother.m. "Probe" = a short run of a
variant of tests/estimation/slice/fs2000_estimate_initial_states.mod under Octave (mh_replic=2), /tmp/eis/probes (results below).

Key facts from the code:
- With the option, check_posterior_sampler_options.m turns on `draw_init_state_from_smoother` unless `draw_init_state_with_rotated_slice`
  is set, and posterior_sampler_iteration.m stops every slice iteration with
  "draw_init_state_from_smoother:: I cannot determine the input arguments for DsgeSmoother" when the objective function is not
  `dsge_likelihood` (dsge_conditional_likelihood_1, dsge_var_likelihood, non_linear_dsge_likelihood, occbin.IVF_posterior).
- dynare_estimation_init.m sets lik_init = 2 before the diffuse-filter check, which then stops with
  "options diffuse_filter, lik_init and/or kalman_algo have contradictory settings".
- dsge_likelihood.m checks `options_.endogenous_prior` before the initial-state branch: with lik_init = 2 it stops with
  "Endogenous prior not supported with non-stationary models".

| # | Restriction (where) | Dynare 7.2 | Plan |
|---|---|---|---|
| 1 | loglinear (estimation.jl, init_states.jl) | runs (its own test fs2000_estimate_initial_states_log.mod) | port |
| 2 | conditional_likelihood | errors at the first slice iteration (objective is dsge_conditional_likelihood_1): probe | refuse with Dynare's message |
| 3 | dsge_var | errors (dsge_var_likelihood): probe | refuse with Dynare's message |
| 4 | heteroskedastic_filter | init_state_endogenous_prior.m gets the 3-D Qvec: probe | per probe |
| 5 | kalman_algo 2 | runs (univariate filter) | port |
| 5b | kalman_algo 3, 4 / diffuse_filter (#6) | errors: "options diffuse_filter, lik_init and/or kalman_algo have contradictory settings" | Dynare's error (JDyn's own check already gives it once the list entry is gone) |
| 7 | endogenous_prior | errors: "Endogenous prior not supported with non-stationary models" (first likelihood evaluation): probe | Dynare's error |
| 8 | order 2, 3 | errors (non_linear_dsge_likelihood): probe | Dynare's error |
| 9 | filter_initial_state block | runs: the likelihood ignores the block (status true), the unconditional smoother of draw_init_state_from_smoother uses it | port |
| 10 | OccBin constraints, piecewise Kalman filter | runs (tests/estimation/slice/bf.mod) | port (first) |
| 10b | OccBin, inversion filter | errors (occbin.IVF_posterior): probe | Dynare's error |
| 11 | several chains (mcmc_driver.jl) | runs (fs2000_estimate_initial_states_log.mod has mh_nblocks=2) | port |
| 12 | x0 (JDyn's starting points) | not reachable from a .mod file | honour as given (documented) |
| 13 | load_mh_file / mh_recover | runs: probe | port |
| 14 | mh_initialize_from_previous_mcmc | runs: probe | port |
| 15 | rotated slice | runs, with a warning ("tends to be very inefficient"): probe | port |
| 16 | slice_initialize_with_mode | runs (needs a mode): probe | port |
| 17 | missing observations (init_states.jl) | runs (DsgeSmoother with missing data) | port |
| 18 | observation_trends | runs | port |
| 19 | draw_init_state_from_smoother without the option | probe | per probe |
| 20 | draw_init_state_with_rotated_slice (samplers.jl) | runs: probe | port |
| 21 | fast_likelihood_evaluation_for_rejection (samplers.jl, refused for every model) | runs (bf.mod); acts only on the piecewise Kalman filter | port |
| 22 | analytic_derivation | errors (dynare_estimation_init.m) | already Dynare's error |

## Log

- 16 Dec: bf.mod under Octave with the `if ~isoctave` guard removed (mh_replic=20 kept: sub_draws=10 needs 10 draws after mh_drop=0.5):
  runs to the end in 17 min (/tmp/eis/bf1). Traced copy with shadow wrappers of dsge_likelihood, draw_init_state_from_smoother,
  occbin.DSGE_smoother, DsgeSmoother: /tmp/eis/bft.
- JDyn's initial log posterior of bf.mod (OccBin PKF, conditional on the estimated initial states): 573.5022029524675; Dynare prints 573.5022.

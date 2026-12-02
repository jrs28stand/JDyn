# refusals2 progress log

Branch `refusals2` (from main 583dfdc). Reference: Dynare 7.2 under Octave 8.4.

## Items 1-3 (done, uncommitted before this entry)

1. estimation options: geweke / rafterylewis / brooksgelman.plotrows convergence options, `additional_optimizer_steps`
   (per-stage `optimization_info.stage_k`), `no_init_estimation_check_first_obs`, `MCMC_jumping_covariance`,
   `estimated_params_remove` (src/estimation.jl `_setup_parameters!`). Open: `estimate_initial_states_endogenous_prior`
   (slice/fs2000_estimate_initial_states) needs the estimated-initial-state machinery JDyn lacks.
2. `oo_.variance_decomposition_ME` / `conditional_variance_decomposition_ME`; the simulated-moments ME draw follows
   disp_moments.m (randn(n_ME, periods) right after the simulation, chol of H) (src/moments.jl).
3. mode_compute 2 (src/sa_dynare.jl `simulated_annealing`), 10 (`simpsa`; Dynare's multiple-contraction bug is reproduced
   only under `replicate_dynare_bugs`), 101 (src/solvopt_dynare.jl, numerical gradients), newrat with optim Hessian 0/2
   (`_mr_hessian` hflag 0 and 1). Each optimiser replayed call by call against Dynare's own .m under Octave
   (test/optim/r_*.m; test/test_refusals2.jl): SA 45201/45201 calls, simpsa 816/816 (bug mode), solvopt 502/502.
   mr_hessian: hflag 0 and 1 agree to about 1e-12 absolute.

## Open / notes
- fs2000_10 (simpsa): not a bit-exact replay on the real likelihood (objective differs in the last digits).
- fs2000_101: Dynare's analytic gradient is replaced by numerical gradients.
- `save(..., 'oo_')` is skipped (struct save unsupported).

## Item 4 (done): prior_function / posterior_function
`_prior_posterior_function!` (src/estimation_internals.jl) calls the user .m per draw (posterior: `posterior_draws` sub-sample of the last
estimation's chains; prior: `prior_draw`), with builtins `set_all_parameters` and `evaluate_steady_state`; results in
`oo_.prior_function_results` / `oo_.posterior_function_results`. prior_function before any estimation builds the Estimation from
estimated_params with a placeholder sample. Gali_2015 files run; mh_optimal_bandwidth / kernel_density_estimate lines are skipped (plots).

## Not done
Item 5 (particle_init2) and item 6 (mode_compute=1).

## Single-file acceptance (before -> after)
conditional_variance_decomposition/example1 wrong->match, example3 match->match; estimation/fs2000_MCMC_jumping_covariance,
fs2000_estimated_params_remove, no_init_estimation_check_first_obs/fs2000_init_check, optimizers/fs2000_2, _5, _101: refused->partial
(different optimiser end point); prior_posterior_function/fs2000_prior_posterior_function port-error->partial.
estimation/fs2000 refused->wrong: JDyn log posterior at Dynare's mode 1214.30386 vs at JDyn's 1214.30392 (difference 6e-5): same optimum,
different end point (rho differs 6e-4); the comparator cannot apply its end-point rule because the final estimation (mode_compute=0) leaves
oo_.posterior.optimization.log_density empty. optimizers/fs2000_10 refused->wrong: simpsa end point differs (del 0.0144 vs 0.0203) because
the likelihood differs from Octave's in the last digits and simpsa is chaotic; the optimiser itself replays Dynare's (816/816 calls).

## Full sweep (accept_rf2_full vs accept_parity6)
match 364 -> 366, partial 74 -> 80, refused 71 -> 56, wrong 133 -> 136, port-error 33 -> 37. Changed verdicts: see the report of the session.
A first version of this branch overrode the other workstream's `evaluate_steady_state` builtin (src/pf_functions.jl); removed (pfwee files back to partial).

## Follow-ups
- copyfile of a missing `*_mh<k>_blck<j>.mat` now refuses (JDyn does not write Dynare's MCMC history files; mh_recover unavailable).
- compare_results_simulation/fs2000_ML(_loglinear): not a levels/logs bug. JDyn's objective is consistent: csminwel from the same start reaches
  log lik 1204.56 (Dynare's newrat end point 1203.75); JDyn's newrat stops at 1193.75 (8 iterations, "no further improvement") on this flat ML
  surface with psi at its bound 1; newrat started at Dynare's mode stays there (1203.84). Different optimiser end point, so dr.ys differs.
- stack-overflow warning with additional_optimizer_steps: appears also with mode_compute=4 + [4]; not isolated (not from posterior_mode alone); harmless so far.

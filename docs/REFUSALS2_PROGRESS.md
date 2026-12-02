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

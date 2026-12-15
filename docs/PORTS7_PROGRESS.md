# ports7 progress (branch ports7, from origin/main b89c058)

## 1. kernel-density-repeated-draws-tolerance
- New `JDynCore/src/repeated_draws.jl` (`RepeatedDraws`, `_repeated_draws_correction`), registry entry, README section regenerated.
- `_posterior_density(...; repeats)`: Dynare's value rule when `repeats === nothing`; corrected sum_g k_g^2/n over groups of identical parameter-draw rows otherwise; `dynare_bug` warns only where the two differ; `replicate_dynare_bugs` keeps Dynare's.
- Wired: oo_.posterior_density (pooled kept draws), plots (PriorsAndPosteriors), pm3 densities (B sub-draws / prior draws), theoretical moments (theta), MeanForecast (sub-draws), PointForecast/PointForecastME (all distinct).
- Upper triangle only for covariance / contemporaneous correlation (`moment_family(pair_only=true)`).
- bandwidth -2 remains refused (documented in the registry text).
- Tests: test/test_posterior_density_repeats.jl, test/test_dynare_bugs.jl (registry).

## 2. steady_state_introduced_nan (Dynare info 24)
- `steady_state_introduced_nan` in steady.jl, applied after the steady-state file / steady_state_model (as evaluate_steady_state_file.m, before the residual check); `SteadyStateError.code == 24` -> linear reject(24, 0.1), nonlinear _NLReject(24, 0.1), prior command info 24. The old "any non-finite parameter" check in `solve` and the nonlinear path is gone.
- Test: test/test_ports7.jl.
- acceptance (single id, tag ports7): moments/fs2000_post_moments match (worker load 390 s after source change)

## 3. pruned_state_space_system (AnSchorfheide_pruned_state_space)
- `_pruned_order2/3(...; sysout)` return A,B,c,C,D,d,Varinov,Var_yi; `_p2_pruned_state_space_system` builds oo/ws struct (indx, indy, A-D, c, d, Varinov, Var_y, Var_yi, E_y, and Corr_y/Corr_yi with useautocorr); order 1 inline. Compare: acceptance run below.

## 4. identification parameter_set posterior_mode/mean/median
- `_IdCtx.posterior` getter (`_xparam_from_oo`), Ramsey_Example_estimation runs in the dev runner and writes <name>_posterior_mode_identif.mat.

## 5. pfwee_learnt_in_dseries
- First divergence (call-by-call trace against Octave, shadow sim1.m / evaluate_steady_state.m): Octave's iterate 2 of the first solve differed (c(1) 1.602799 vs 1.602783) from identical iteration-1 residual: the terminal steady state. Octave's evaluate_steady_state.m line 69-71 sets the auxiliary variables of the guess from exo_ss (guess x_aux = 1.05) before dynare_solve; JDyn's `_steady_state` did this only without a guess. With the guess aux = 1.0 the trust-region solve stopped at c = 1.687477 (|F| < tolf) instead of 1.6875 (Octave 1.687499995749786). Fix in steady.jl; dates variant now equals Octave's endo_simul to the last digit.

## 6. Single-id acceptance after items 3-6 (comparator, ref = accept_ref_replay for override ids)
- stochastic_simulations/pruning/AnSchorfheide_pruned_state_space: match (46 rows, pruned.* rows included)
- optimal_policy/Ramsey/Ramsey_Example_estimation: match (166 rows; ignored: dr.sdim, optimization_info)
- deterministic_simulations/pfwee_learnt_in_dseries: match (8 rows)
- estimation/fs2000_init_from_previous: match (342 rows; selected without --all now)
- moments/fs2000_post_moments: match

## 7. LaTeX outputs (partial)
`JDynCore/src/latex_outputs.jl`: identification collinearity tables (`identification(tex)`), `collect_latex_files` binder.
Verified: identification/as2007/as2007 and identification/correlated_errors/fs2000_corr match; all 10 .tex files each are identical to the Octave references (time stamp line aside).
Not done: generate_trace_plots TeX loaders, gsa/ls2003prior dyn_latex_table outputs, estimate_initial_states_endogenous_prior. No unit test for the tex writers (covered by the two acceptance ids).

# Refusals: classification and fix list

Generated from main 525410d. Re-run of every non-matching file on that main (`ACCEPT_TAG=classify`, one worker, `--force`) over the earlier sweep store `/home/claude/accept_accfix` (the planned base `accept_acc2` no longer exists). 133 files are refused or port-error; every one is in exactly one class below. The class is the cause of the first refusal, confirmed by reading the .mod file and the message. Out-of-memory kills were matched against `dmesg` (memory cgroup kills of a julia worker at 4.6-6.2 GB resident) and are not counted as JDyn failures except in the memory section.

| class | meaning | files |
|---|---|---|
| T | a Dynare toolbox / feature area JDyn has not ported: `excluded` through `test/acceptance/accept_scope_jdyn.json` (reason: toolbox not ported (yet)) | 25 |
| F | fixable gap: a missing statement, option or field, or a feature (work queue below) | 84 |
| F-bug | port-errors that are JDyn bugs (listed separately below, not features) | 18 |
| D | not comparable for reasons outside JDyn | 2 |
| O | other, explained | 1 |
| memory | worker killed by out of memory when run alone | 3 |
| total | | 133 |

After the scope update (24 of the 25 T files become `excluded`; `method_of_moments/CET/cet_interface` fails with a MATLAB error rather than a refusal, so the scope file cannot exclude it), the sweep reports refused 66 (was 90), excluded 73 (was 49), compared set 773 (was 797); match 304, partial 88, wrong 171, port-error 43 are unchanged. 18 stale scope ids that now run (ecb/*, pac/trend-component-27..29, identification/as2007/*) were removed from the scope file. The `"rng":"octave"` key written by current main makes random-dependent fields comparable, which moves simulated-path and simulated-moment files from `match` to `wrong` (see the wrong section); this is a comparator effect, not a regression. Sizes: S under a day, M a few days, L a week or more (rough).

## F: fix list, sorted by files unblocked per effort

Effort weights for the sort: S 0.5, S-M 1, M 2, M-L 3, L 5 days.

| # | group | files | size | exact missing piece |
|---|---|---|---|---|
| 1 | preprocessor_inc_files | 10 | S-M | **DONE (refusals1, 9ed5410): all 10 substitution files match.** include files `<fname>/model/pac-expectations/*.inc` and `var-expectations/*.inc` that Dynare's preprocessor writes for example1 and `substitution.mod` @#includes: not produced by JDyn's preprocessor run (find the flag/output that writes them) |
| 2 | data_readers | 7 | S-M | dseries/data readers: .xlsx/.xls data files (data/mod1a, dates/dseries_interact, recursive/ls2003_bayesian_xls), `data(series=ds)` with a dseries of the workspace (dates/fs2000, fs2000_dseries_b, fs2000_calib_dseries, fs2000_het_dates), `set_time` |
| 3 | estimation_options | 7 | S-M | estimation options JDyn refuses: conditional_likelihood (1, M; DONE in parity5 a7233ae, fast_kalman_filter too), convergence.geweke / rafterylewis / additional_optimizer_steps (estimation/fs2000, S), no_init_estimation_check_first_obs (S), estimate_initial_states_endogenous_prior (2, M), estimated_params_remove (S); fs2000_MCMC_jumping_covariance needs the `hh` variable of the mode file (S) **refusals2: DONE except estimate_initial_states_endogenous_prior (needs estimated initial states; open); see docs/REFUSALS2_PROGRESS.md** |
| 4 | pfwee_learnt_in | 2 | S | **DONE (refusals1, e354ea1): both files partial (same 5.6e-06 deviation as their integer-period twins).** `learnt_in` given as a date with perfect_foresight_setup called without first/last_simulation_period: take the period from the shocks block as Dynare does |
| 5 | osr_opt_algo | 2 | S | `osr` with opt_algo 1 (Octave optim's active-set fmincon): ported in r4 (src/fmincon_octave.jl, bit-identical SQP iterates; mode_compute=1 too); opt_algo 3 is a port of Octave's fminunc (same iterations/function count as Octave on osr_obj_corr_algo_3, 52/239). **Resolved (r4)** |
| 6 | initval_histval_series | 3 | S-M | **DONE (refusals1, d98cf9d): 2 match; smoother2histval/fs2000_simul wrong, cause proven (JDyn's own fs2000_smooth mode differs from Octave's; with Octave's params and histval file it equals the reference to 2.7e-14).** `initval_file(series=, first_obs=, last_obs=, first_simulation_period=...)` and `histval_file` in perfect foresight |
| 7 | mh_recover | 6 | M | `mh_recover` option: recover a crashed Metropolis run from its temporary files (the files copy the finished run in the .mod file, or ship the tmp files) |
| 8 | var_trend_models | 5 | M | **DONE (refusals1, 68f9fbf): all 5 match, legacy tcm2-5 and vm4 partial -> match; tcm7 kept by `save` of 3-D arrays.** var_model / trend_component_model results (oo_.var.<name>.ar, oo_.var.<name>.CompanionMatrix, oo_.trend_component.<name>.ar) (tcm1, vm1-3 legacy) and the generated <fname>.trend_component_ar_a0 function (tcm6) |
| 9 | mode_compute | 4 | M | mode_compute 2 (simulated annealing), 10 (simpsa), 101 (solvopt); newrat with optim(Hessian,2) **refusals2: DONE (2, 10, 101, newrat Hessian 0/2); fs2000_10 ends at a different point (simpsa not bit-exact on the real likelihood), fs2000_101 uses numerical gradients** |
| 10 | oo_fields | 2 | S-M | results fields the mods read: oo_.conditional_variance_decomposition_ME and oo_.variance_decomposition_ME (2 files) **refusals2: DONE** |
| 11 | walsh_cycle_reduction | 1 | S | stoch_simul(dr_cycle_reduction_tol=...) / dr=cycle_reduction: honour the option (or solve with the cycle-reduction algorithm) |
| 12 | identification_posterior_mode | 1 | S | `identification(parameter_set=posterior_mode)` |
| 13 | pfwee_marginal_linearization | 3 | M | **OPEN (refusals1, 219402e): implemented (sim1/sim2 hand-over between information periods), files run but are wrong / fail their own check; cause not established, see docs/REFUSALS1_PROGRESS.md.** marginal linearization (homotopy_linearization_fallback / marginal_linearization) together with expectation errors (pfwee) |
| 14 | particle_init2 | 3 | M | `nonlinear_filter_initialization=2` (ergodic variance from a 5000-period simulation) **refusals2: not done in refusals2** |
| 15 | prior_posterior_function | 3 | M | `prior_function` / `posterior_function` statements and oo_.prior_function_results / oo_.posterior_function_results **refusals2: DONE (fs2000_prior_posterior_function; Gali_2015 files run, their kernel-density plot lines are skipped)** |
| 16 | shock_paths | 2 | M | `shock_paths` statement (controlled / anticipated shock paths) in perfect foresight |
| 17 | heteroskedastic_filter | 2 | M | heteroskedastic_filter: univariate smoother, correlated measurement errors **Resolved (r4)** |
| 18 | smoother_redux | 2 | M | `smoother_redux` (reduced-state smoother) **Resolved (r4)** |
| 19 | smoother_misc | 2 | M | occbin smoother `smoothed_state_uncertainty` (NKM_calib_smoother); `filter_initial_state` on a lagged variable (fs2000_kalman_initial_2_lag) **Resolved (r4)** |
| 20 | particle_other | 3 | M-L | particle filters: filter_algorithm=gmf (M); estimation at order 3 with particle options (Liu_West, local_state_space_iteration_3_test; L) |
| 21 | prior_command | 2 | M | the `prior` command (plot, table, moments, simulate, optimize) |
| 22 | order_gt3 | 4 | L | stochastic simulation at order > 3 (burnside_k_order 7, ep/burnside 4, neo_growth_k_order 6): the preprocessor output stops at order 3; neo_growth_ramsey_k_order fails earlier (invalid JSON read from the preprocessor at that order: a bug) |
| 23 | sep | 4 | L | stochastic extended path: hybrid_order > 1 (ep/hybrid/rs), integration Stroud-Cubature-5 (ep/integration/burnside); ep/zeroshocks/rs and rstrue run but the SEP series are wrong (bug) |
| 24 | homotopy_exclude_varexo | 1 | M | perfect_foresight_solver(homotopy_exclude_varexo, homotopy_max_completion_share, homotopy_linearization_fallback): option and oo_.deterministic_simulation.sim1 field |
| 25 | pruned_oo | 1 | M | oo_.pruned / pruned_SS results of `stoch_simul(pruning)` (the file reloads another test's results) |
| 26 | model_inversion_leads | 1 | M-L | `model_inversion` for models with leads (deterministic inversion) |
| 27 | occbin_restrict_state_space | 1 | L | OccBin estimation with likelihood.restrict_state_space=false **Resolved (r4)** |

### Files per group

**1. preprocessor_inc_files** (10, S-M)

- `pac/trend-component-14/substitution`
- `pac/var-5/substitution`
- `pac/var-6/substitution`
- `pac/var-7/substitution`
- `pac/var-8/substitution`
- `pac/var-9/substitution`
- `var-expectations/6-with-time-shift/substitution`
- `var-expectations/6/substitution`
- `var-expectations/7/substitution`
- `var-expectations/8/substitution`

**2. data_readers** (7, S-M)

- `data/mod1a`
- `dates/dseries_interact`
- `dates/fs2000`
- `estimation/heteroskedastic_shocks/fs2000_het_dates`
- `fs2000/fs2000_calib_dseries`
- `fs2000/fs2000_dseries_b`
- `recursive/ls2003_bayesian_xls`

**3. estimation_options** (7, S-M)

- `estimation/conditional-likelihood/1/fs2000_estimation_conditional`
- `estimation/fs2000`
- `estimation/fs2000_MCMC_jumping_covariance`
- `estimation/fs2000_estimated_params_remove`
- `estimation/no_init_estimation_check_first_obs/fs2000_init_check`
- `estimation/slice/bf`
- `estimation/slice/fs2000_estimate_initial_states`

**4. pfwee_learnt_in** (2, S)

- `deterministic_simulations/pfwee_learnt_in_dseries`
- `deterministic_simulations/pfwee_learnt_in_dseries_bare_1st_period`

**5. osr_opt_algo** (2, S)

- `optimal_policy/OSR/osr_obj_corr_algo_1`
- `optimal_policy/OSR/osr_obj_corr_algo_3`

**6. initval_histval_series** (3, S-M)

- `histval_initval_file/ramst_initval_file_with_dseries`
- `histval_initval_file/sim_exo_lead_lag_initvalf`
- `smoother2histval/fs2000_simul`

**7. mh_recover** (6, M)

- `estimation/MH_recover/fs2000_recover`
- `estimation/MH_recover/fs2000_recover_2`
- `estimation/MH_recover/fs2000_recover_3`
- `estimation/MH_recover/fs2000_recover_tarb`
- `estimation/MH_recover/fs2000_recover_tmp`
- `estimation/MH_recover/fs2000_slice_recover`

**8. var_trend_models** (5, M)

- `trend-component-and-var-models/legacy/tcm1`
- `trend-component-and-var-models/legacy/vm1`
- `trend-component-and-var-models/legacy/vm2`
- `trend-component-and-var-models/legacy/vm3`
- `trend-component-and-var-models/tcm6`

**9. mode_compute** (4, M)

- `optimizers/fs2000_10`
- `optimizers/fs2000_101`
- `optimizers/fs2000_2`
- `optimizers/fs2000_5`

**10. oo_fields** (2, S-M)

- `conditional_variance_decomposition/example1`
- `conditional_variance_decomposition/example3`

**11. walsh_cycle_reduction** (1, S)

- `decision_rules/first_order/walsh`

**12. identification_posterior_mode** (1, S)

- `optimal_policy/Ramsey/Ramsey_Example_estimation`

**13. pfwee_marginal_linearization** (3, M) -- ports2: `pfwee_marginal_linearization` now MATCHES (cause found and fixed, see docs/PORTS2_PROGRESS.md item 2); the two `pfwee_homotopy_*marginal*` files run but Octave's own result is numerical garbage (singular matrices, negative consumption at the end of its path), so they stay `wrong` by construction.

- `deterministic_simulations/pfwee_homotopy_marginal_linearization`
- `deterministic_simulations/pfwee_homotopy_marglin_condpaths`
- `deterministic_simulations/pfwee_marginal_linearization`

**14. particle_init2** (3, M)

- `particle/first_spec`
- `particle/first_spec_MCMC`
- `particle/local_state_space_iteration_k_test`

**15. prior_posterior_function** (3, M)

- `estimation/system_prior_restriction/Gali_2015`
- `examples/estimation/gali_2015`
- `prior_posterior_function/fs2000_prior_posterior_function`

**16. shock_paths** (2, M)

- `deterministic_simulations/ramst_shock_paths_controlled`
- `deterministic_simulations/ramst_shock_paths_pfwee`

**17. heteroskedastic_filter** (2, M)

- `estimation/heteroskedastic_shocks/fs2000_het`
- `estimation/heteroskedastic_shocks/fs2000_het_corr`

**18. smoother_redux** (2, M)

- `kalman_filter_smoother/fs2000_smoother_redux`
- `kalman_filter_smoother/trend_cycle_smoother_redux`

**19. smoother_misc** (2, M)

- `kalman_initial_state/fs2000_kalman_initial_2_lag`
- `occbin/filter/NKM_calib_smoother`

**20. particle_other** (3, M-L)

- `particle/dsge_base_Liu_West`
- `particle/dsge_base_gmf`
- `particle/local_state_space_iteration_3_test`

**21. prior_command** (2, M)

- `gsa/ls2003a`
- `gsa/ls2003prior`

**22. order_gt3** (4, L)

- `decision_rules/k_order/burnside_k_order`
- `ep/burnside`
- `optimal_policy/neo_growth_k_order`
- `optimal_policy/neo_growth_ramsey_k_order`

**23. sep** (4, L)

- `ep/hybrid/rs`
- `ep/integration/burnside`
- `ep/zeroshocks/rs`
- `ep/zeroshocks/rstrue`

**24. homotopy_exclude_varexo** (1, M)

- `deterministic_simulations/homotopy_exclude_varexo`

**25. pruned_oo** (1, M)

- `stochastic_simulations/pruning/AS_pruned_state_space_red_shock`

**26. model_inversion_leads** (1, M-L)

- `model-inversion/nk-2/invert`

**27. occbin_restrict_state_space** (1, L)

- `occbin/filter/NKM_non_restrict_state_space`

## Bugs (port-errors that are JDyn bugs)

These fail with an error, not with a refusal message; each is a JDyn defect to fix, listed apart from the feature queue.

| # | group | files | size | defect |
|---|---|---|---|---|
| B1 | ns_steady_state | 5 | S-M | FIXED on bugs1 for the steady state (3 match; 2 files now differ in the diffuse smoother, see BUGS1_PROGRESS.md). Was: BUG: the steady state of the fs2000 non-stationary models at the calibrated parameters is not found (residual 0.008 / 0.011) when the file has no estimated_params block or runs lik_init: Dynare solves it (steady_state_model block) |
| B2 | mhm_singular | 2 | S | BUG: modified harmonic mean marginal density inverts a singular matrix for a very short chain (mh_replic=20): SingularException in marginal_density_mhm (estimation.jl) |
| B3 | example1_noprint | 1 | S | FIXED on bugs1 (partial: Dynare quirk). Was: BUG: stochastic_simulations/example1_noprint: steady state NaN (same model as example1, which runs) |
| B4 | ME_checks | 4 | M | BUG: fs2000ns_* files whose own checks fail (SmoothedMeasurementErrors / Likelihoods do not match: univariate vs multivariate diffuse filter with measurement errors on the generated data) |
| B5 | osr_algo9 | 1 | S | BUG: osr opt_algo=9: the file's own check "Parameters should be identical" fails |
| B6 | optimizers_fs2000_w | 1 | S | BUG: mode_compute=@custom function handle: MethodError Int64(::String) |
| B7 | occbin_two_constraints | 2 | M-L | FIXED on bugs1 (old RANLIB generator, shocks(surprise,overwrite), results.mat field order). Was: BUG: OccBin with two constraints (dynrbc): OccbinMaxitError, no convergence in 300 iterations at period 14 |
| B8 | dennis_estim | 1 | M | BUG: discretionary_policy + estimation (dennis_1_estim): log posterior not finite at the initial values (generalised eigenvalues 0/0) although dennis_1 solves |
| B9 | particle_sis_nan | 1 | M | BUG: particle/dsge_base_sis: initial likelihood NaN with filter_algorithm=sis |

### Files per bug group

**B1. ns_steady_state** (5, S-M)

- `kalman/lik_init/fs2000_ns_lik_init_2`
- `kalman/lik_init/fs2000_ns_lik_init_3`
- `kalman/lik_init/fs2000_ns_lik_init_5`
- `kalman_filter_smoother/fs2000_smoother_only_ns`
- `kalman_initial_state/fs2000_ns_smoother_only_initial_state`

**B2. mhm_singular** (2, S)

- `moments/fs2000_post_moments`
- `smoother2histval/fs2000_smooth_stoch_simul`

**B3. example1_noprint** (1, S)

- `stochastic_simulations/example1_noprint`

**B4. ME_checks** (4, M)

- `kalman/likelihood_from_dynare/fs2000ns_corr_ME`
- `kalman/likelihood_from_dynare/fs2000ns_corr_ME_missing`
- `kalman/likelihood_from_dynare/fs2000ns_uncorr_ME`
- `kalman/likelihood_from_dynare/fs2000ns_uncorr_ME_missing`

**B5. osr_algo9** (1, S)

- `optimal_policy/OSR/osr_obj_corr_algo_9`

**B6. optimizers_fs2000_w** (1, S)

- `optimizers/fs2000_w`

**B7. occbin_two_constraints** (2, M-L)

- `occbin/model_irrcap_twoconstraints/dynrbc`
- `occbin/model_irrcap_twoconstraints/dynrbc_0_std_shocks`

**B8. dennis_estim** (1, M)

- `discretionary_policy/dennis_1_estim`

**B9. particle_sis_nan** (1, M)

- `particle/dsge_base_sis`

## T: toolboxes not ported (excluded through the scope file)

Scope entries in `test/acceptance/accept_scope_jdyn.json` (feature, reason `toolbox not ported (yet)`, ids and an `expect` regex of the refusal message).

| toolbox | missing piece | files |
|---|---|---|
| ms_sbvar | Markov-switching SBVAR / DSGE toolbox: svar_identification, markov_switching, ms_estimation, ms_simulation, ms_irf, ms_forecast, ms_variance_decomposition, ms_compute_mdd (the preprocessor writes no Julia output for them) | 10 |
| bvar | Bayesian VAR a la Sims: bvar_density, bvar_forecast, bvar_irf | 1 |
| method_of_moments | method_of_moments command with matched_moments / matched_irfs blocks (GMM, SMM, IRF matching); JDyn skips the statement and the file then fails on M_.matched_moments / oo_.mom | 8 |
| skewed | **DONE (docs/SKEWED_SHOCKS.md).** skewed shocks and skewed Kalman filter: set_shock_skew_value, skewed_kalman options | 2 |
| partial_information | **DONE (docs/PARTIAL_INFORMATION.md).** partial information solution (stoch_simul(partial_information), PCL solver) | 4 |

`estimation/method_of_moments/CET/cet_interface` is T but stays `port-error` in the report: it fails inside the .mod with `Reference to non-existent field 'mom'` (a MATLAB error), which the scope file does not treat as a refusal. The AnScho files fail on `M_.matched_moments_orig = M_.matched_moments`; the other method_of_moments files first run without the statement and show as wrong (see below).

**ms_sbvar** (10)

- `ms-sbvar/BVAR_contemp_reduced_form`
- `ms-sbvar/test_exclusions`
- `ms-sbvar/test_exclusions_nc`
- `ms-sbvar/test_lower_cholesky`
- `ms-sbvar/test_lower_cholesky_a`
- `ms-sbvar/test_lower_cholesky_nc`
- `ms-sbvar/test_ms_variances`
- `ms-sbvar/test_ms_variances_repeated_runs`
- `ms-sbvar/test_upper_cholesky`
- `ms-sbvar/test_upper_cholesky_nc`

**bvar** (1)

- `bvar_a_la_sims/bvar_standalone`

**method_of_moments** (8)

- `estimation/method_of_moments/AnScho/AnScho_GMM_estimParams0`
- `estimation/method_of_moments/AnScho/AnScho_GMM_estimParams1`
- `estimation/method_of_moments/AnScho/AnScho_GMM_estimParams2`
- `estimation/method_of_moments/AnScho/AnScho_SMM_estimParams0`
- `estimation/method_of_moments/AnScho/AnScho_SMM_estimParams1`
- `estimation/method_of_moments/AnScho/AnScho_SMM_estimParams2`
- `estimation/method_of_moments/AnScho/AnScho_matched_moments`
- `estimation/method_of_moments/CET/cet_interface`

**skewed** (2)

- `kalman_skewed/ireland2004_bayes`
- `kalman_skewed/ireland2004_stoch_simul`

**partial_information** (4)

- `partial_information/PItest3aHc0PCLsimModPiYrVarobsAll`
- `partial_information/PItest3aHc0PCLsimModPiYrVarobsCNR`
- `partial_information/Partial_ramsey`
- `partial_information/Partial_steady_state_model`

## D: outside JDyn

- **depends_on_other_test** (1): file loads the output of another test (tcm6 results; tcm8 follows tcm6, which JDyn refuses)
  - `trend-component-and-var-models/tcm8`
- **env_branch** (1): chooses a branch with user_has_octave_package(...): depends on the Octave packages of the reference (here lyapunov_fp; lyapunov=fixed_point is ported in r4)
  - `kalman/lyapunov/fs2000_lyap`

The other files that pydyn lists as D (`mode_file` consumers, `MH_recover`, `var-expectations/4`) are not D here: the entries run in order in one scratch folder, so the producing test runs first. MH_recover is an F item because JDyn lacks the option. `optimizers/fs2000_1/3/7` run in JDyn (the branch on the Octave package is taken) and are `wrong` against a reference that chose the other branch.

## O: other

- **deliberate_refusal** (1): `filter_initial_state` with the diffuse filter is refused on purpose (Dynare 7.2 applies the transition matrix twice to the prescribed state; replicate_dynare_bugs=true is the documented route) **Resolved (23 Dec review): estimation applies it once, as dsge_likelihood.m does; the smoother corrects Dynare's second application by default**
  - `kalman_initial_state/fs2000_smoother_only_initial_state`

## Memory: files that die of out of memory (JDyn finding, not a toolbox gap)

Three MCMC files run alone, one worker, after the box was quiet (6.3 GB free at the end), all end the same way: the julia worker is killed by the memory cgroup (`dmesg`: "Memory cgroup out of memory: Killed process ... julia") after about 370 s, and the harness records `worker process died (crash/OOM)`. Peak resident size, sampled every 5 s by `/tmp/mplot/mem.sh`:

| file | peak RSS sampled | dmesg anon-rss at the kill | outcome alone |
|---|---|---|---|
| observation_trends_and_prefiltering/MCMC/Trend_prefilter_MC | 4.63 GB | 4.72 GB | killed |
| observation_trends_and_prefiltering/MCMC/Trend_prefilter_first_obs_MC | 4.79 GB | 4.82 GB | killed |
| observation_trends_and_prefiltering/MCMC/Trend_loglin_no_prefilt_first_obs_MC | 4.91 GB | 5.50 GB | killed |

Earlier shared-box kills of the same files reached up to 6.2 GB (`Killed process 12023 ... anon-rss:6236204kB`). A file that runs alone and still dies is not a box accident: resident size grows steadily during the Metropolis run (the draws/posterior or the per-draw smoother/state storage is kept in memory), so this is excess memory in JDyn (Dynare's Octave run of the same files completes), to be fixed by streaming the draws to disk or by not keeping per-draw state. Class: F (JDyn memory defect), size M; the 3 files are not counted in the F table above. The cgroup limit seen here is about 4.7-5.5 GB, below the 8 GB of the box.

Other OOM casualties found in the first sweep were matched to `dmesg` and re-run: `pac/trend-component-9/example1` runs ok, `occbin/filter/NKM_non_restrict_state_space` is refused with a real message (F, listed above); they are not memory failures.


## Wrong files: cause breakdown

171 files have verdict `wrong`. Each is placed in one cause; max abs diff is the largest field difference in the comparator row.

| cause | files |
|---|---|
| documented Dynare quirk (accept_known.json) | 32 |
| optimiser / sampler end point | 9 |
| estimation on data generated with random draws | 24 |
| simulated paths differ (Octave random stream not replayed) | 54 |
| simulated moments differ (random draws) | 11 |
| output shape (eigval count, gamma_y cells) | 6 |
| tolerance (perfect foresight, both stop at 1e-5) | 4 |
| homotopy end point (Dynare solver stop) | 3 |
| method_of_moments statement skipped (T toolbox) | 10 |
| JDyn difference to investigate (possible real bug) | 18 |

**documented Dynare quirk (accept_known.json)**

- `analytic_derivatives/fs2000_analytic_derivation`: steady_state max abs diff 1.17e-01; posterior.optimization.mode max abs diff 2.00e+00; mle_mode.parameters.alp max abs diff 8.36e-02
- `analytic_derivatives/fs2000_analytic_derivation_diag_H`: steady_state max abs diff 1.13e-01; posterior.optimization.mode max abs diff 4.98e-02; posterior.optimization.Variance max abs diff 2.21e-05
- `deterministic_simulations/homotopy_linearization_condpaths`: endo_simul max abs diff 4.92e+05; steady_state max abs diff 4.41e+05
- `deterministic_simulations/homotopy_marglinearization_condpaths`: endo_simul max abs diff 1.07e+07; steady_state max abs diff 7.30e+06
- `deterministic_simulations/pfwee_homotopy_linearization_condpaths`: endo_simul max abs diff 5.08e+06; steady_state max abs diff 3.34e+06
- `deterministic_simulations/rbc_det5`: endo_simul max abs diff 5.33e-05
- `external_function/extfun_in_mlv`: dr.ghxx max abs diff 2.46e-04; dr.ghuu max abs diff 4.83e-07; dr.ghxu max abs diff 5.92e-06
- `external_function/first_deriv_given`: dr.ghxx max abs diff 2.46e-04; dr.ghuu max abs diff 4.83e-07; dr.ghxu max abs diff 5.92e-06
- `external_function/first_deriv_given_dll`: dr.ghxx max abs diff 2.46e-04; dr.ghuu max abs diff 4.83e-07; dr.ghxu max abs diff 5.92e-06
- `external_function/no_deriv_given`: dr.ghxx max abs diff 1.23e-03; dr.ghuu max abs diff 2.42e-06; dr.ghxu max abs diff 2.96e-05
- `external_function/no_deriv_given_dll`: dr.ghxx max abs diff 1.23e-03; dr.ghuu max abs diff 2.42e-06; dr.ghxu max abs diff 2.96e-05
- `kalman_filter_smoother/check_variable_dimensions/fs2000_ML`: dr.ys max abs diff 7.12e+04; dr.ghx max abs diff 2.28e-02; dr.ghu max abs diff 2.58e-02
- `kalman_filter_smoother/compare_results_simulation/fs2000_ML`: dr.ys max abs diff 7.13e+05; dr.ghx max abs diff 1.12e+06; dr.ghu max abs diff 7.13e+05
- `kalman_filter_smoother/compare_results_simulation/fs2000_ML_loglinear`: dr.ys max abs diff 8.83e+05; dr.ghx max abs diff 3.53e-02; dr.ghu max abs diff 1.88e-02
- `kalman_filter_smoother/test_compute_Pinf_Pstar`: Smoother.Init_State.tren1 max abs diff 5.16e-03; Smoother.Init_State.tren2 max abs diff 1.99e-03; Smoother.Init_State.tren3 max abs diff 5.34e-03
- `kalman_initial_state/fs2000_kalman_initial`: posterior.optimization.mode max abs diff 1.47e-01; posterior.optimization.Variance max abs diff 1.99e-03; posterior.optimization.log_density max abs diff 8.31e+00
- `model_diagnostics/example2_block_model_diag`: steady_state max abs diff 5.47e-03
- `observation_trends_and_prefiltering/ML/Trend_loglinear_no_prefilter`: posterior.optimization.log_density max abs diff 9.95e+01; posterior_std_at_mode.parameters.const_y finite in one program, NaN/Inf; posterior_std_at_mode.parameters.const_p finite in one program, NaN/I
- `observation_trends_and_prefiltering/ML/Trend_loglinear_no_prefilter_first_obs`: posterior.optimization.log_density max abs diff 1.60e+02; posterior_std_at_mode.parameters.const_y finite in one program, NaN/Inf; posterior_std_at_mode.parameters.const_p finite in one program, NaN/I
- `observation_trends_and_prefiltering/ML/Trend_no_prefilter`: posterior.optimization.log_density max abs diff 9.95e+01; posterior_std_at_mode.parameters.const_y finite in one program, NaN/Inf; posterior_std_at_mode.parameters.const_p finite in one program, NaN/I
- `observation_trends_and_prefiltering/ML/Trend_no_prefilter_first_obs`: posterior.optimization.log_density max abs diff 1.60e+02; posterior_std_at_mode.parameters.const_y finite in one program, NaN/Inf; posterior_std_at_mode.parameters.const_p finite in one program, NaN/I
- `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars`: dr.ghx max abs diff 2.82e+00; dr.ghu max abs diff 4.10e-03; dr.eigval max abs diff 3.22e-02
- `optimal_policy/OSR/osr_example_objective_correctness`: dr.ghx max abs diff 2.49e-06; dr.ghu max abs diff 9.15e-07; dr.gx max abs diff 3.24e-07
- `optimal_policy/OSR/osr_obj_corr_algo_4`: dr.ghx max abs diff 2.49e-06; dr.ghu max abs diff 9.15e-07; dr.gx max abs diff 3.24e-07
- `optimal_policy/Ramsey/ramsey_ex_aux`: autocorr {1}: max abs diff 8.40e-02; planner_objective_value.conditional.zero_initial_multiplier max abs diff 1.34e-01; planner_objective_value.conditional.steady_initial_multiplier max abs diff 1.34e
- `solve_algo_12_14/purely_backward_12`: endo_simul max abs diff 2.59e-05
- `solve_algo_12_14/purely_backward_14`: endo_simul max abs diff 2.59e-05
- `solve_algo_12_14/purely_forward_12`: endo_simul max abs diff 4.65e-05
- `solve_algo_12_14/purely_forward_14`: endo_simul max abs diff 4.65e-05
- `solve_algo_12_14/simul_backward_14`: exo_simul max abs diff 5.54e+00; endo_simul max abs diff 2.55e+02
- `steady_state/homotopy/homotopy1_test`: steady_state max abs diff 5.19e-04
- `steady_state/ramst_solve_algo_0`: steady_state max abs diff 1.18e+01

**optimiser / sampler end point**

- `estimation/slice/fs2000_slice_use_prior`: posterior_mode.parameters.alp max abs diff 1.75e-02; posterior_mode.parameters.bet max abs diff 9.90e-04; posterior_mode.parameters.gam max abs diff 1.55e-03
- `observation_trends_and_prefiltering/ML/Trend_loglinear_prefilter`: posterior.optimization.log_density max abs diff 1.03e+02; posterior_std_at_mode.parameters.g_y finite in one program, NaN/Inf; posterior_std_at_mode.parameters.g_p finite in one program, NaN/Inf
- `observation_trends_and_prefiltering/ML/Trend_loglinear_prefilter_first_obs`: posterior.optimization.log_density max abs diff 1.64e+02; posterior_std_at_mode.parameters.g_y finite in one program, NaN/Inf; posterior_std_at_mode.parameters.g_p finite in one program, NaN/Inf
- `observation_trends_and_prefiltering/ML/Trend_no_prefilter_selected_var`: posterior.optimization.log_density max abs diff 5.99e+01; posterior_std_at_mode.parameters.const_y finite in one program, NaN/Inf; posterior_std_at_mode.parameters.const_p finite in one program, NaN/I
- `observation_trends_and_prefiltering/ML/Trend_prefilter`: posterior.optimization.log_density max abs diff 1.03e+02; posterior_std_at_mode.parameters.g_y finite in one program, NaN/Inf; posterior_std_at_mode.parameters.g_p finite in one program, NaN/Inf
- `observation_trends_and_prefiltering/ML/Trend_prefilter_first_obs`: posterior.optimization.log_density max abs diff 1.64e+02; posterior_std_at_mode.parameters.g_y finite in one program, NaN/Inf; posterior_std_at_mode.parameters.g_p finite in one program, NaN/Inf
- `recursive/ls2003`: dr.ghx max abs diff 9.60e-01; dr.ghu max abs diff 8.71e-01; dr.eigval max abs diff 1.52e-01
- `recursive/ls2003_bayesian`: posterior.optimization.mode max abs diff 5.90e-01; posterior.optimization.Variance max abs diff 6.89e-02; posterior.optimization.log_density max abs diff 4.72e-01
- `recursive/ls2003_bayesian_csv`: posterior.optimization.mode max abs diff 5.90e-01; posterior.optimization.Variance max abs diff 6.88e-02; posterior.optimization.log_density max abs diff 4.72e-01

**estimation on data generated with random draws**

- `arima/mod1a`: posterior.optimization.mode max abs diff 2.33e-02; posterior.optimization.Variance max abs diff 1.94e-05; posterior.optimization.log_density max abs diff 9.23e+00
- `arima/mod1b`: dr.ghx max abs diff 2.34e-02; dr.eigval max abs diff 2.34e-02; posterior.optimization.mode max abs diff 2.34e-02
- `arima/mod1c`: posterior.optimization.mode max abs diff 3.66e-02; posterior.optimization.Variance max abs diff 8.71e-04; posterior.optimization.log_density max abs diff 1.03e+01
- `arima/mod2a`: dr.ghx max abs diff 7.14e-02; dr.eigval max abs diff 4.65e-02; posterior.optimization.mode max abs diff 1.50e-01
- `arima/mod2b`: dr.ghx max abs diff 7.23e-02; dr.eigval max abs diff 4.50e-02; posterior.optimization.mode max abs diff 1.38e-01
- `arima/mod2c`: dr.ghx max abs diff 7.14e-02; dr.ghu max abs diff 1.50e-01; dr.eigval max abs diff 4.66e-02
- `dsge-var/dsgevar_forward_calibrated_lambda`: posterior.optimization.mode max abs diff 3.74e-01; posterior.optimization.Variance max abs diff 1.27e-01; posterior.optimization.log_density max abs diff 2.36e+01
- `dsge-var/dsgevar_forward_estimated_lambda`: posterior.optimization.mode max abs diff 4.07e-01; posterior.optimization.Variance max abs diff 1.47e-01; posterior.optimization.log_density max abs diff 2.58e+01
- `dsge-var/simul_hybrid`: autocorr {1}: max abs diff 2.20e-01; variance_decomposition max abs diff 8.52e+00
- `kalman/likelihood_from_dynare/fs2000_corr_ME`: dr.ys max abs diff 9.85e+00; dr.ghx max abs diff 1.97e-01; dr.ghu max abs diff 9.84e+00
- `kalman/likelihood_from_dynare/fs2000_corr_ME_missing`: dr.ys max abs diff 9.85e+00; dr.ghx max abs diff 1.97e-01; dr.ghu max abs diff 9.84e+00
- `kalman/likelihood_from_dynare/fs2000_uncorr_ME`: dr.ys max abs diff 2.79e+02; dr.ghx max abs diff 5.72e+00; dr.ghu max abs diff 2.78e+02
- `kalman/likelihood_from_dynare/fs2000_uncorr_ME_missing`: likelihood_at_initial_parameters max abs diff 3.16e-02; forecast.Mean.m max abs diff 2.02e-06; forecast.Mean.P max abs diff 1.19e-04
- `kalman_filter_smoother/algo1`: dr.ghx max abs diff 7.07e-02; dr.ghu max abs diff 1.53e-01; dr.eigval max abs diff 6.83e-02
- `kalman_filter_smoother/algo2`: dr.ghx max abs diff 7.07e-02; dr.ghu max abs diff 1.53e-01; dr.eigval max abs diff 6.83e-02
- `kalman_filter_smoother/algo3`: dr.ghx max abs diff 7.58e-02; dr.ghu max abs diff 1.30e-01; dr.eigval max abs diff 6.97e-02
- `kalman_filter_smoother/algo4`: dr.ghx max abs diff 7.58e-02; dr.ghu max abs diff 1.30e-01; dr.eigval max abs diff 6.97e-02
- `kalman_filter_smoother/algo4a`: dr.ghx max abs diff 7.42e-02; dr.ghu max abs diff 1.35e-01; dr.eigval max abs diff 7.29e-02
- `kalman_filter_smoother/algo4b`: dr.ghx max abs diff 7.42e-02; dr.ghu max abs diff 1.35e-01; dr.eigval max abs diff 7.29e-02
- `kalman_filter_smoother/algoH1`: dr.ghx max abs diff 7.06e-02; dr.ghu max abs diff 1.53e-01; dr.eigval max abs diff 6.83e-02
- `kalman_filter_smoother/algoH2`: dr.ghx max abs diff 7.06e-02; dr.ghu max abs diff 1.53e-01; dr.eigval max abs diff 6.83e-02
- `kalman_filter_smoother/algoH3`: dr.ghx max abs diff 7.56e-02; dr.ghu max abs diff 1.29e-01; dr.eigval max abs diff 7.47e-02
- `kalman_filter_smoother/gen_data`: autocorr {1}: max abs diff 8.83e-02; variance_decomposition max abs diff 1.52e+02
- `kalman_filter_smoother/test_compute_Pinf_Pstar_data`: autocorr {1}: max abs diff 1.95e+00; variance_decomposition max abs diff 1.01e+01

**simulated paths differ (Octave random stream not replayed)**

- `model-inversion/bk-3a-nlsolve/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 8.56e+00
- `model-inversion/bk-3a/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 8.56e+00
- `model-inversion/bk-3b-nlsolve/varmodel`: exo_simul max abs diff 4.74e+00; endo_simul max abs diff 2.56e+00
- `model-inversion/bk-3b/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 2.30e+00
- `model-inversion/bk-4-nlsolve/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 5.35e+00
- `model-inversion/bk-4/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 5.35e+00
- `model-inversion/bk-5-nlsolve/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 5.26e+00; dr.eigval max abs diff 5.21e-02
- `model-inversion/bk-5/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 5.26e+00; dr.eigval max abs diff 5.21e-02
- `model-inversion/bk-6/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 2.08e+01
- `model-inversion/bk-7/varmodel`: exo_simul max abs diff 4.40e-01; endo_simul max abs diff 2.17e+00
- `model-inversion/bk-8/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 5.30e+00
- `model-inversion/bk-9/msm1`: exo_simul max abs diff 7.24e-01; endo_simul max abs diff 2.27e+00
- `model-inversion/bk-9/msm2`: exo_simul max abs diff 6.02e-01; endo_simul max abs diff 2.27e+00
- `model-inversion/bk-diff-1/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 1.26e+02
- `model-inversion/bk-diff-4/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 2.37e+02
- `model-inversion/bk-diff-5/varmodel`: exo_simul max abs diff 4.40e+00; endo_simul max abs diff 2.67e+02; dr.eigval max abs diff 4.06e-02
- `pac/trend-component-1/example1`: exo_simul max abs diff 4.74e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-10/example1`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf; pac.pacman.ssr max abs diff 3.34e+01
- `pac/trend-component-11/example1`: exo_simul max abs diff 2.69e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-12/example1`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf; pac.pacman.ssr max abs diff 3.34e+01
- `pac/trend-component-14/example1`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-19/example1`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf; pac.pacman.ssr max abs diff 3.38e+01
- `pac/trend-component-19/example2`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf; pac.pacman.ssr max abs diff 3.44e+01
- `pac/trend-component-19/example3`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf; pac.pacman.ssr max abs diff 3.38e+01
- `pac/trend-component-2/example1`: exo_simul max abs diff 4.74e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-28/example1`: exo_simul max abs diff 4.74e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-28/example2`: exo_simul max abs diff 4.74e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-28/example3`: exo_simul max abs diff 4.74e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-28/example4`: exo_simul max abs diff 6.70e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-28/example5`: exo_simul max abs diff 4.74e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-28/example6`: exo_simul max abs diff 4.35e+00; endo_simul size (37, 50) vs Dynare (37, 6
- `pac/trend-component-3/example1`: exo_simul max abs diff 4.74e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-4/example1`: exo_simul max abs diff 6.70e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-5/example1`: exo_simul max abs diff 4.74e+00; endo_simul finite in one program, NaN/Inf
- `pac/trend-component-9/example1`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf; pac.pacman.ssr max abs diff 3.37e+01
- `pac/var-1/example1`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf
- `pac/var-2/example1`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf
- `pac/var-3/example1`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf
- `pac/var-4/example1`: exo_simul max abs diff 4.40e+00; endo_simul finite in one program, NaN/Inf
- `pac/var-5/example1`: exo_simul max abs diff 2.69e+00; endo_simul finite in one program, NaN/Inf
- `pac/var-6/example1`: exo_simul max abs diff 2.69e+00; endo_simul finite in one program, NaN/Inf
- `pac/var-7/example1`: exo_simul max abs diff 2.69e+00; endo_simul finite in one program, NaN/Inf
- `pac/var-8/example1`: exo_simul max abs diff 2.69e+00; endo_simul finite in one program, NaN/Inf
- `pac/var-9/example1`: exo_simul max abs diff 2.69e+00; endo_simul finite in one program, NaN/Inf
- `shock_decomposition/shock_decomp_backward`: exo_simul max abs diff 4.65e+00; endo_simul finite in one program, NaN/Inf
- `solve_algo_12_14/simul_backward_reference`: exo_simul max abs diff 5.54e+00; endo_simul max abs diff 2.55e+02
- `stochastic-backward-models/solow_cd`: exo_simul max abs diff 3.96e-01; endo_simul max abs diff 5.52e+114
- `stochastic_purely_forward/stochastic_purely_forward`: exo_simul max abs diff 1.05e+00; endo_simul size (2000,) vs Dynare (1999,); autocorr {1}: max abs diff 2.22e-02
- `var-expectations/10/example1`: exo_simul max abs diff 2.56e-01; endo_simul max abs diff 1.10e+00
- `var-expectations/12/example1`: exo_simul max abs diff 2.56e-01; endo_simul max abs diff 1.17e+02
- `var-expectations/6-with-time-shift/example1`: exo_simul max abs diff 6.16e-01; endo_simul max abs diff 1.08e+02
- `var-expectations/6/example1`: exo_simul max abs diff 6.16e-01; endo_simul max abs diff 1.08e+02
- `var-expectations/7/example1`: exo_simul max abs diff 4.35e-01; endo_simul max abs diff 6.37e+00
- `var-expectations/8/example1`: exo_simul max abs diff 4.35e-01; endo_simul max abs diff 1.17e+03

**simulated moments differ (random draws)**

- `estimation/fs2000_calibrated_covariance`: autocorr {1}: max abs diff 8.68e-02
- `loglinear/example4_exp_histval`: autocorr {1}: max abs diff 1.67e-01; variance_decomposition max abs diff 4.31e+01
- `loglinear/example4_loglinear`: variance_decomposition max abs diff 3.98e+00; autocorr {1}: max abs diff 1.64e-02
- `loglinear/example4_loglinear_histval`: autocorr {1}: max abs diff 1.67e-01; variance_decomposition max abs diff 4.31e+01
- `moments/test_AR1_spectral_density`: skewness max abs diff 2.92e-03; kurtosis max abs diff 8.48e-03
- `shock_decomposition/example1_calib_shock_decomp`: autocorr {1}: max abs diff 3.09e-01; variance_decomposition max abs diff 5.47e+01
- `steady_state/Gali_2015_chapter_6_4`: irfs.pi_w_ann_eps_a max abs diff 2.74e-09; irfs.pi_p_ann_eps_z max abs diff 1.15e-10
- `stochastic_purely_forward/stochastic_purely_forward_with_static`: autocorr {1}: max abs diff 2.22e-02
- `stochastic_simulations/example2_simul_replic`: autocorr {1}: max abs diff 4.73e-02; variance_decomposition max abs diff 6.70e+01
- `stochastic_simulations/histval_predetermined`: autocorr {1}: max abs diff 9.04e-01; variance_decomposition max abs diff 3.94e+02
- `stochastic_simulations/histval_sto`: autocorr {1}: max abs diff 5.97e-01; variance_decomposition max abs diff 1.07e+02

**output shape (eigval count, gamma_y cells)**

- `decision_rules/second_order/ds1`: dr.eigval size (4,) vs Dynare (3,)
- `decision_rules/second_order/ds2`: dr.eigval size (4,) vs Dynare (3,)
- `pac/trend-component-2-mce/example_sto`: dr.eigval size (21,) vs Dynare (20,); autocorr {1}: max abs diff 9.04e-02; variance_decomposition max abs diff 4.69e+00
- `stochastic_simulations/fs2000_k_order_simul`: gamma_y cell count 6 vs Dynare 8
- `stochastic_simulations/pruning/AnSchorfheide_pruned_state_space`: gamma_y cell count 6 vs Dynare 7
- `stochastic_simulations/pruning/fs2000_pruning`: gamma_y cell count 6 vs Dynare 8

**tolerance (perfect foresight, both stop at 1e-5)**

- `deterministic_simulations/Solow_no_varexo`: endo_simul max abs diff 3.31e-05
- `deterministic_simulations/simul_ZLB_purely_forward`: endo_simul max abs diff 1.39e-05
- `solve_algo_12_14/purely_backward_reference`: endo_simul max abs diff 4.91e-05
- `solve_algo_12_14/purely_forward_reference`: endo_simul max abs diff 1.05e-04

**homotopy end point (Dynare solver stop)**

- `deterministic_simulations/homotopy_endval_steady_linearization`: steady_state max abs diff 2.43e+05
- `deterministic_simulations/homotopy_marginal_linearization`: steady_state max abs diff 3.38e+06
- `deterministic_simulations/pfwee_homotopy_linearization`: endo_simul max abs diff 5.17e+06; steady_state max abs diff 3.35e+06

**method_of_moments statement skipped (T toolbox)**

- `estimation/method_of_moments/AFVRR/AFVRR_MFB`: dr.eigval max abs diff 3.83e-02
- `estimation/method_of_moments/AFVRR/AFVRR_MFB_RRA`: dr.eigval max abs diff 2.72e-02
- `estimation/method_of_moments/CET/cet_imh`: steady_state max abs diff 5.58e-01
- `estimation/method_of_moments/CET/cet_mh_posterior_mode`: steady_state max abs diff 2.37e-01
- `estimation/method_of_moments/CET/cet_mle`: steady_state max abs diff 4.88e-01
- `estimation/method_of_moments/CET/cet_slice`: steady_state max abs diff 2.37e-01
- `estimation/method_of_moments/CET/cet_tarb`: steady_state max abs diff 5.44e-01
- `estimation/method_of_moments/RBC/RBC_MoM_Andreasen`: steady_state max abs diff 3.19e+00
- `estimation/method_of_moments/RBC/RBC_MoM_GMM_gradient_optim`: steady_state max abs diff 3.19e+00
- `estimation/method_of_moments/RBC/RBC_MoM_optimizer`: steady_state max abs diff 3.19e+00

**JDyn difference to investigate (possible real bug)**

- `discretionary_policy/dennis_1`: autocorr {1}: max abs diff 1.87e-01; variance_decomposition max abs diff 1.46e+01; planner_objective_value.conditional max abs diff 2.76e-01
- `expectations/expectation_nested`: dr.ghx max abs diff 1.89e-07; dr.ghu max abs diff 2.00e-07; dr.gx max abs diff 1.29e-07
- `kalman_filter_smoother/fs2000a`: Smoother.Init_State.d max abs diff 8.23e-05; Smoother.Init_State.n max abs diff 5.34e-05; Smoother.Init_State.l max abs diff 4.46e-05
- `lmmcp/SMOPEC`: steady_state max abs diff 3.01e+06
- `observation_trends_and_prefiltering/calib_smoother/Tr_no_prefil_f_obs_loglin_cal_smoother`: Smoother.Init_State.Y_obs max abs diff 1.01e-03; Smoother.Init_State.P_obs max abs diff 4.48e-04; Smoother.Init_State.junk2 max abs diff 6.40e-01
- `observation_trends_and_prefiltering/calib_smoother/Tr_no_prefilt_first_obs_cal_smooth`: Smoother.Init_State.Y_obs max abs diff 1.01e-03; Smoother.Init_State.P_obs max abs diff 4.48e-04; Smoother.Init_State.junk2 max abs diff 6.40e-01
- `observation_trends_and_prefiltering/calib_smoother/Tr_no_prefilter_calib_smoother`: FilteredVariablesKStepAhead max abs diff 1.08e+01; FilteredVariablesShockDecomposition max abs diff 5.64e+00; SmoothedVariables.Y_obs max abs diff 6.27e-03
- `observation_trends_and_prefiltering/calib_smoother/Tr_no_prefilter_loglin_calib_smoother`: FilteredVariablesKStepAhead max abs diff 1.08e+01; FilteredVariablesShockDecomposition max abs diff 5.64e+00; SmoothedVariables.Y_obs max abs diff 6.27e-03
- `observation_trends_and_prefiltering/calib_smoother/Tr_prefil_f_obs_loglin_cal_smoother`: Smoother.Constant.Y_obs max abs diff 5.03e-05; Smoother.Constant.P_obs max abs diff 8.16e-05; Smoother.Constant.junk2 max abs diff 1.23e-01
- `observation_trends_and_prefiltering/calib_smoother/Tr_prefilt_first_obs_cal_smooth`: Smoother.Constant.Y_obs max abs diff 5.03e-05; Smoother.Constant.P_obs max abs diff 8.16e-05; Smoother.Constant.junk2 max abs diff 1.23e-01
- `observation_trends_and_prefiltering/calib_smoother/Tr_prefilter_calib_smoother`: Smoother.Constant.Y_obs max abs diff 3.95e-05; Smoother.Constant.P_obs max abs diff 8.22e-05; Smoother.Constant.junk2 max abs diff 1.02e-01
- `observation_trends_and_prefiltering/calib_smoother/Tr_prefilter_loglin_calib_smoother`: Smoother.Constant.Y_obs max abs diff 3.95e-05; Smoother.Constant.P_obs max abs diff 8.22e-05; Smoother.Constant.junk2 max abs diff 1.02e-01
- `occbin/filter/NKM_0_std_shocks`: occbin.smoother.SmoothedVariables.n max abs diff 3.02e-03; occbin.smoother.SmoothedVariables.yg max abs diff 2.00e-06; occbin.smoother.SmoothedVariables.wf max abs diff 1.03e-02
- `optimal_policy/OSR/osr_example_param_bounds`: dr.ghx max abs diff 1.46e-04; dr.ghu max abs diff 4.21e-05; dr.eigval max abs diff 1.47e-05
- `optimal_policy/Ramsey/ramsey_histval`: planner_objective_value.conditional.zero_initial_multiplier max abs diff 3.34e+01; planner_objective_value.conditional.steady_initial_multiplier max abs diff 3.34e+01
- `optimizers/fs2000_1`: dr.eigval max abs diff 5.71e-01; steady_state max abs diff 1.32e+01
- `optimizers/fs2000_3`: dr.eigval max abs diff 5.30e-02; steady_state max abs diff 1.32e+01
- `optimizers/fs2000_7`: dr.eigval max abs diff 3.52e-02; steady_state max abs diff 1.50e+01

Reading of the groups:

- Documented quirk / end point / random-data / random-path / simulated-moment groups (about 130 files) are not JDyn defects: Dynare's own quirk, a flat objective with a different optimiser end point, or Octave's random stream that cannot be replayed bit for bit; both programs compute the same thing on different numbers.
- Output shape (6): `dr.eigval` has one more entry than Dynare in ds1, ds2 and `example_sto`, and `gamma_y` has fewer cells in the pruning files: JDyn side, small.
- Tolerance (4) and homotopy (3): both stop at their own tolerance; the homotopy steady states differ at the 1e5-1e6 scale because the end point of a failed homotopy is arbitrary.
- Real JDyn differences (18): the calib_smoother Trend files (8, `Smoother.Init_State` / `Smoother.Constant` and `FilteredVariablesKStepAhead`: size 1e-3 to 1e1 in fields, a likely smoother bug with prefilter/first_obs and calib_smoother), `occbin/filter/NKM_0_std_shocks` (smoothed variables, 1e-2), `discretionary_policy/dennis_1` (autocorr 0.19, planner objective 0.28), `optimal_policy/Ramsey/ramsey_histval` (conditional planner objective differs by 33), `lmmcp/SMOPEC` (steady state 3e6), `expectations/expectation_nested` (ghx 2e-7), `kalman_filter_smoother/fs2000a` (Init_State 8e-5), `optimal_policy/OSR/osr_example_param_bounds` (ghx 1e-4).

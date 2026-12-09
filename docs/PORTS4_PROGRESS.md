# PORTS4 progress (9 Dec)
Branch ports4 from 175400c. Items per task list; status below.

## Item 1 (port errors)
- optimizers/fs2000_w: mode_compute = name of a user .m optimiser (estimation.jl: sentinel -1 + csminwel1 builtin with a JuliaObjective). Acceptance: match.
- trend-component tcm8: M_.params assigned a longer column is kept whole (matlab/session.jl params_extra); Octave keeps 62x1 while param_nbr=58. Acceptance: match.
- model-inversion nk-1/nk-2 invert: forward-looking model_inversion (backward.jl _model_inversion_forward, port of model_inversion.m / pydyn). Acceptance: match both.

## Item 2 (perfect foresight 1e-5 differences)
- Cause: the period-by-period solver of purely backward/forward/static models (perfect_foresight.jl `_pf_solve_period`) was a Newton + NLsolve fallback,
  not Dynare's dynare_solve. Now `_dynare_solve` (options_.solve_algo, dynatol.f/x, simul.maxit). Reference files match exactly.
- solve_algo 12/14: time-recursive block simulation (new src/time_recursive.jl: setup_time_recursive_block_simul, sim1_purely_*, simul_nonlinear_model;
  block functions run by the MATLAB interpreter on the preprocessor's scratch `onlymodel` files). simul_backward_model accepts 12.
- Acceptance: Solow_no_varexo, simul_ZLB_purely_forward, solve_algo_12_14/purely_backward_{12,14,reference}, purely_forward_{12,14,reference},
  purely_static_{12,14}, simul_backward_{12,14,reference}: match.
- OPEN: deterministic_simulations/pfwee_learnt_in_dseries (1.98e-5). Dynare's own pfwee_learnt_in (integer periods) and _dseries differ by 7e-6 in the
  same first information-period solve (Octave: iteration 2 err 0.00232658 vs 0.00232856 with identical oo_ inputs I could dump) so the dates path
  of Dynare takes a different route that I did not find; JDyn's dates variant also differs from JDyn's integer variant by 2.3e-5 (should be identical
  by construction of the file). Not resolved within the time box.
## Item 3: stochastic_purely_forward(+_with_static): simult.m drops the first of iter+maximum_lag columns -> periods-1 columns when maximum_lag=0
  (results.jl). Acceptance: both match.

## Item 6 (rbc_non_stationary_obs)
- initial_condition_decomposition statement now stores oo_.initval_decomposition and shock_decomposition_info.initval_decomposition.parameter_set (results_shockdec.jl `_icd_statement!`). Acceptance: kalman_filter_smoother/rbc_non_stationary_obs match.

## Item 7a (expectations/expectation_nested)
- Cause: fill_auxiliary (steady.jl) assumed equation i defines auxiliary i and made two Gauss-Seidel sweeps; nested expectation() auxiliaries are listed against their dependency order and not in variable order, so AUX_EXPECT_LEAD_* stayed 0 in oo_.steady_state (Dynare: 1.3833, 0.6916, 0.6916). Now the defining equation is found by lhs name and sweeps run to convergence. Acceptance: expectation_nested match, expectation match.

## Item 7b (lmmcp/SMOPEC)
- steady(solve_algo=10) was warned about and replaced by solve_algo 4 (no bounds): d ran to -3e6. Now `_solve_static` runs the lmmcp port on the static model with the complementarity bounds (evaluate_steady_state.m / static_mcp_problem), and the post-solve residual check ignores equations of variables at a bound (dynare_solve.m eq_to_ignore). Acceptance: lmmcp/SMOPEC match. solve_algo=11 (PATH) remains unavailable.

## Item 7c (model_diagnostics/example2_block_model_diag)
- model(block) without bytecode now follows evaluate_steady_state.m's block branch (time_recursive.jl `_block_steady`): dynare_solve per block on the preprocessor's +fname/+block/static_<b>.m, then the block evaluated; before, the whole static model went through solve_algo 4. Added the interpreter builtin getPowerDeriv (the block files call it). Acceptance: example2_block_model_diag match (y=0.07759, k=2.4055, b=0); regression matches: rbc_det1, ramst_block_mfs1, ramst_static_tag_block, walsh1_ssm_block, steady_state_operator/block.

## Item 8 (Ramsey)
- ramsey_histval: shocks(overwrite) did not clear M_.det_shocks (the driver writes `M_.det_shocks = struct([])`), so the later evaluate_planner_objective used the u(1)=1 of the first block as initial shock. Cleared in `_shocks!` (model.jl). Acceptance: match.
- ramsey_ex_aux: NOT done (skewness 7.9e-6, kurtosis 8e-8, autocorr 7e-8 only; Octave SPQR path in the sparse solve of the aux variables; no first divergence located within the time box).

## Item 10 (options_.varlist)
- Already stored for estimation with a list on main. Added check_list_of_variables semantics (results_estimation.jl `_check_list_of_variables`): dsge_var+bayesian_irf -> varobs; consider_all_endogenous / _and_auxiliary / consider_only_observed; else all original endogenous when bayesian_irf, moments_varendo, smoother, filter_step_ahead or forecast is set, else a 0x1 cell; also set on the mode_compute=0 smoother-only path. consider_only_observed was never recorded as a flag (estimation.jl) and is now. Evidence: the stored varlist of kalman/block/fs2000 is the observed list and fs2000_smoother_only's the 14 endogenous (reference: same); both files match in the comparator. Not checked in a run: dsge-var, fs2000_calibrated_covariance, post_moments (their reference lists are what the function returns by construction; not run for time). The calib_smoother algo* files (reference empty, port the file's list) and smoother2histval (17 vs 14 names) are still different: left open.

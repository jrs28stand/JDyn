# OccBin settings: state of the port (branch opt-occbin)
Remove at the end.
- Item 2, done in the code: smoother with heteroskedastic_filter, observation_trends, filter_step_ahead, filter_covariance, smoothed_state_uncertainty, smoother_redux, diffuse
  filter; heteroskedastic_filter in the piecewise Kalman filter (JDyn ignored it silently). Test: test_occbin_smoother_opts.jl.
- Item 1, done but for one case to run again (init_regime_history given by MATLAB lines, s4 in test_occbin_lines.jl): likelihood.status, filter.guess_regime,
  init_regime_history, init_binding_indicator, smoother.linear_smoother, smoother.store_results; no effect: likelihood.piecewise_only, simul.irfshock, shock_decomp.i_var.
- Items 1 and 2, to run again after all edits: test_occbin_fast, _estimation, test_obc_estimation, test_report25, test_option_fields, test_option_policy.
- Items 3 to 6: open.

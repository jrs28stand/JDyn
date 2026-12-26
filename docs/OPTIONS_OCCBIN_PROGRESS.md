# OccBin settings: state of the port (branch opt-occbin)
Remove at the end.
- Item 2, done in the code: smoother with heteroskedastic_filter, observation_trends, filter_step_ahead, filter_covariance, smoothed_state_uncertainty, smoother_redux, diffuse
  filter; heteroskedastic_filter in the piecewise Kalman filter (JDyn ignored it silently). Test: test_occbin_smoother_opts.jl.
- Item 2, open: test of the fast filter against the exact one with changing variances and a cycling search; Octave references of the likelihood options (in /tmp/occo/l1).
- Item 1, begun: filter.guess_regime, smoother.linear_smoother, smoother.store_results are read; likelihood.status and the option tables are open.
- Items 3 to 6: open.

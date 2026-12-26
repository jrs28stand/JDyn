# OccBin settings: state of the port (branch opt-occbin)
Remove at the end.
- Items 1, 2, 4: done and tested (test_occbin_lines, _smoother_opts, _plots; test_occbin_fast, _estimation, _report25, test_obc_estimation, test_option_fields green).
- Item 3 (posterior bands with OccBin): waits for the linear bands of opt-est (posterior_moments.jl is being changed there).
- Item 5 (particle filter, importance sampling): being written.
- Item 6: open.
- To report: pydyn uses the wrong period's shock covariance before first_period_occbin_update in the multivariate filter (its likelihood differs from Octave's there: h row 5);
  ignores filter.guess_regime, init_regime_history, linear_smoother, store_results without a word; writes the LaTeX loaders of plot_irfs/plot_regimes into graphs instead of latex.

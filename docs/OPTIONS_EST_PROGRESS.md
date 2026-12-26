# Estimation settings from pydyn: progress (branch opt-est, 26 December 2026)

References: test/ref_options (pydyn's cases, Octave's numbers in octave.json); test/test_options_estimation.jl has the helpers, the tests follow.

| Item | State |
|---|---|
| 1 small settings, model_comparison | prior-mode start, harmonic tolerance, conditional_likelihood.order, no-effect fields equal to Octave; simpsa, hessian penalty, mh_init_scale not yet run |
| 2 seed line | worked already: seed_field_mh and seed_field_smc equal to Octave; global_stream now "no effect"; algo to check |
| 3 dsge_var with prefilter / mode_compute=5 | code written, not yet run |
| 4 bands of filter_covariance, smoothed_state_uncertainty | code written, not yet run |
| 5 smoother_redux | correlated measurement errors work (1.4e-12); after a diffuse phase: code written, not yet run |
| 6 kalman_algo=4 with correlated measurement errors, heteroskedastic | worked already (1.3e-16) |
| 7 slice sampler | maximize, mode_files as a line: code written, not yet run |
| 8 forecast varexo_det loglinear | JDyn gives NaN / wrong bands (q_xdlog, q_xdl1); open. Throw sites of the posterior stage: open |
| 9 unknown names | open |
| 10 dataset, particle, mh lines | open |

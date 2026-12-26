# Estimation settings from pydyn: progress (branch opt-est, 26 December 2026)

References: test/ref_options (pydyn's cases, Octave's numbers in octave.json); test/test_options_estimation.jl has the helpers, the tests follow.

| Item | State |
|---|---|
| 1 small settings, model_comparison | equal to Octave; simpsa, penalised Hessian, mh_init_scale (references in ref_options) still to run |
| 2 seed line | worked already: seed_field_mh and seed_field_smc equal to Octave; global_stream now "no effect"; algo to check |
| 3 dsge_var with prefilter / mode_compute=5 | done, 5e-14 |
| 4 bands | FilterCovariance done; State_uncertainty to check with bandsme (b.mod has a true value of zero) |
| 5 smoother_redux | done: ldif 3e-13, lme 1.4e-12 |
| 6 kalman_algo=4 with correlated measurement errors, heteroskedastic | worked already (1.3e-16) |
| 7 slice sampler | maximize, mode_files as a line: code written, not yet run |
| 8 | varexo_det with loglinear equal to Octave. Throw sites gone through against pydyn: prior_restrictions with estimated initial states, mode_compute=6 after another optimiser and from a mode file's Hessian, estimate() with smoother/forecast over the draws: code written, not yet run |
| 9 unknown names | code written (check_names, option_fields.jl), not yet run |
| 10 dataset, particle, mh lines | open |

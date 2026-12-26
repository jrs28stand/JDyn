# Estimation settings from pydyn: state on 26 December 2026, paused until Tuesday (branch opt-est)

All ten items are written; test/test_options_estimation.jl passes (every reference case equal to Octave or within the tolerance stated there).
Guide: docs/OPTIONS_ESTIMATION.md.

Existing test files run on this branch and passed: test_option_fields, test_option_policy, test_samplers, test_dsge_var, test_estimation,
test_smoother, test_posterior, test_results_estimation, test_nonlinear_estimation, test_bugs4_est.

NOT YET RUN: test_optimizers_exact, test_occbin_estimation, test_forecast, test_parity_varexo_det, test_analytic, test_gsa, test_sampler_fields,
test_r4, test_user_report, test_perf_seeds, test_mom, test_dynare_bugs.

OPEN: test_eis.jl gave no result. The Julia session died in it four times (one of them seen at 3.9 GB, killed for memory). It is not known whether
this branch causes that: run it on commit 347ce74 too, one test set at a time.
Suspects here: slice_maximize and the changes to run_chain (mcmc_driver.jl), the products of N and V (smoother.jl).

Not run through dynare(): prior restrictions with estimated initial states (mode_compute=6 stages and the other items have Octave cases).
Remove this file when the list is done.

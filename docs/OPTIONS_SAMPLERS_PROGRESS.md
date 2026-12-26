# Samplers and nonlinear-filter options from pydyn: progress (branch opt-samplers, paused 26 December 2026)

| Item | State |
|---|---|
| 1 dime_mcmc | done; chains bit-identical to Octave (test/test_smc_samplers.jl) |
| 2 online | done; bit-identical at orders 1 and 2, 1e-12 at order 3 |
| 3 posterior analyses after hssmc, dsmh | done; particles bit-identical, oo_ within 1e-9 |
| 4 smc_posterior_mode_estimation, mode_file | done; within 1e-9 |
| 5 trends, heteroskedastic_filter, endogenous_prior at order 2+ | done; equal to pydyn (1e-9) and the exact Kalman filter (test/test_nonlinear_options.jl) |
| 6 other rows | pruning at order 3 with sis, apf: done. Orders above 3: open (local_state_space_iteration_k; `KOrderForm` in src/online.jl is the start) |

WIP, not yet run after the changes: test_nonlinear_estimation.jl (its smoother/forecast lines were changed), test_nonlinear_corrected.jl (a run of both did not finish in 9 minutes, no
output seen), test_estimation.jl ("option checks" changed), test_samplers.jl, test_fidelity5.jl, test_options_estimation.jl, the ensemble-filter and OccBin tests that use obc_enkf.jl.

Left: these regression tests; add test_smc_samplers.jl and test_nonlinear_options.jl to test/runtests.jl; docs/NONLINEAR_FILTERS.md (three options, order-3 pruning), docs/OPTIONS_ESTIMATION.md,
CAPABILITIES.md, METHODS_AUDIT.md (rows 127, 142), README; accept_scope_jdyn.json (Liu_West in scope; compare with pydyn's replay reference);
speed of likelihoods against pydyn; remove this note.

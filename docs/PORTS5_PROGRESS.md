# PORTS5 progress (9-10 Dec)
Branch ports5 from 8a87d67 (includes ports4). Dev runner /tmp/jr-ports5, acceptance out /home/claude/accept_ports5 (`/tmp/acc.sh <id>...` wraps run+compare).

## Item 1 (ramsey_ex_aux)
- `_mldivide` (optimal_policy.jl) sends a rectangular A through `_os_dmsolve` (dmperm + SPQR) in Octave mode.
- First divergence: NOT the multiplier solve alone. Call-by-call trace against Octave (shadow dyn_ramsey_static.m logging x, xx, A, y, -A\y): at the very first call
  the steady-state vector (c from the user's find_c.m -> csolve) differed by 1e-14 because the interpreter's `csolve` builtin was a generic NLsolve root finder, not csolve.m.
  Fix: the builtin runs a faithful port of csolve.m (occbin_filter.jl `csolve`, now with gradfun=nothing = forward-difference gradient, and Octave-stream randn for the random search);
  dyn_ramsey_static's own csolve no longer evaluates f0 twice (6 calls as Octave, was 8). Then `mult = (-A)\y` through `_os_dmsolve` (Octave mode, rectangular).
- Evidence: all six Octave dyn_ramsey_static calls bit-equal in x, xx, y and mult; dr.ys of the file bit-equal to Octave's. Test: test/test_ports5.jl.

## Item 2 (no value from the port)
- pfwee.controlled_paths_by_period (6 pfwee files): now the periods x periods struct array of setup.m (empty 0x0 fields without controlled paths), pf_functions.jl `_pf_cp_grid` / `_pf_cp_from_grid`; the solver reads the grid. Non-empty case checked against pydyn's Octave log (ramst_pfwee_controlled_paths, 30x30): same elements.
- convergence.raftery_lewis (recover_2, conditional x2, independent_mh, morris/nk_est): Dynare always writes oo_.convergence.raftery_lewis(b).parameter_names (last loop of mcmc_diagnostics.m) even with the indicator off. Fixed (mcmc_diagnostics.jl).
- estimation/slice/fs2000_slice_use_prior: (a) slice runs the diagnostics below 2000 draws (Dynare's `~slice && NumberOfDraws<=2000` return) -> oo_.convergence; (b) oo_.posterior.optimization.{mode,Variance,log_density} = [] for every sampler without a mode (was only SMC). TracePlot .tex files not done (plots).
- fs2000_with_weibull_prior cross-covariances: cause was the posterior stage passing an empty list that overrode consider_only_observed (moments over all 14 endogenous). Posterior stage now uses options_.varlist = check_list_of_variables (also PosteriorIRF / smoother list, item 6). Run: covariance.Mean has only gp_obs, gy_obs now.
- Checked in the dev runner with the current tree (no acceptance run: see below): fs2000k3_m moments (mean/var/skewness... all produced), gamma_y cells (fs2000_pruning: 8 cells), histval_sto variance_decomposition (bit-equal to the reference printout), smoother2histval fs2000_smooth_stoch_simul varlist (17 names). These sweep rows were from before ports4/earlier merges.
- NOT done: bvar_density / bvar_forecast (toolbox +bvar, ~700 lines, no pydyn port either; statements still in UNIMPLEMENTED_STATEMENTS), rbc_occbin dr, dynrbc occbin.linear_smoother.*, simul_backward_12 exo/endo_simul, pfwee_learnt_in_dseries.
## Not done (time): item 6 pydyn bug ids (22 ids in pydyn's registry not in JDyn's: ad-*, particle-*, cvd-me-nodecomposition, check-calibrated-covariances-no-correlation, dsge-var-sample-size, posterior-measurement-error-cholesky, slice-init-state-missing-ys0, dynare-solve-block-columns ...), check(markowitz), estimate_initial_states_endogenous_prior, item 7.
## Acceptance: no acceptance worker was run after the ramsey batch (a fresh worker precompiles ~7 min; main asked to avoid it while fidelity4's suite precompiles). Verdicts pending: only the Ramsey id was run (before the csolve fix: still skewness 8.9e-6; after the fix the trace is bit-equal).

## Acceptance verdicts (one worker, ids batch, Octave mode + octave RNG, tree 712ff50)
match: ramsey_ex_aux, pfwee, pfwee_learnt_in (pfwee_* siblings share the code), fs2000_with_weibull_prior, fs2000_independent_mh, fs2000k3_m, example4_exp_histval, fs2000_k_order_simul, histval_predetermined, histval_sto, pruning/fs2000_pruning.
partial: fs2000_slice_use_prior (only the 6 TracePlot .tex files Dynare writes with options_.TeX=1 remain).
refused (unchanged): Ramsey_Example_estimation (identification parameter_set=posterior_mode not ported).

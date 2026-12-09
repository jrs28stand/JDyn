# fidelity5 progress log (branch fidelity5 from main 65f91e3)

Standard (Jacob): no difference is accepted as noise without the first divergence found by a call-by-call trace from identical
inputs, then a fix or a replay proof naming the diverging operation; no tolerance relaxed.
Scratch: /tmp/fid5w (Octave traced runs via /tmp/fid5w/octrun.sh = fid4's, using fid3's traced dsge_likelihood in /tmp/fid4w/dyn).
Single-id acceptance: /tmp/fid5acc.sh <ids> (ACCEPT_TAG=fid5, out /home/claude/accept_fid5); rows: python3 /tmp/fid5v.py <ids>.
Runner: /tmp/jr-fid5.

## Item 1: occbin/filter/NKM_0_std_shocks (occbin.smoother.* wrong) -- DONE (match)
Not the PKF: the file's second estimation uses the inversion filter as smoother (options_.occbin.smoother.inversion_filter = 1).
dynare_estimation_1.m / save_display_classical_smoother_results.m then write only oo_.occbin.smoother.regime_history (from
occbin.IVF_posterior) and the top-level oo_ fields (store_smoother_results.m); the rest of oo_.occbin.smoother (SmoothedVariables,
realtime_regime_history, T0, ...) stays the first estimation's piecewise Kalman smoother. JDyn replaced oo_.occbin.smoother with
the IVF results. evaluate_smoother.m (calib_smoother) writes only oo_.occbin.smoother.error_flag (1 for IVF codes 303/304/306).
Fix: `_store_occbin_smoother!` (src/occbin_estimation.jl) with `context` (:estimation / :evaluate from calib_smoother).
After: all compared occbin.smoother values match (so the first estimation's PKF smoother equals Octave's within rtol 1e-8: no
regime-tie divergence seen in this file). Then the not-produced rows: DsgeSmoother's / DSGE_smoother's other outputs
occbin.linear_smoother.{epsilonhat, trend_coeff, aK (1 x n x T+1, one-step-ahead filtered deviations in decision-rule order,
aK(1,:,1)=0), alphahat0} and occbin.smoother.aK, now written (`_occbin_aK`). Acceptance: NKM_0_std_shocks wrong -> match; also
occbin/model_irrcap_twoconstraints/dynrbc and dynrbc_0_std_shocks partial -> match. NKM_calib_smoother / NKM_non_restrict_state_space
still refused as before (smoothed_state_uncertainty, restrict_state_space=false). Test: test_occbin_estimation.jl (NKM testset, oo_ storage after PKF then IVF, and calib_smoother's).

## Item 2: estimation/hssmc/dsge_base_hssmc, particle/dsge_base_HSSMC -- DONE (both match)
Trace: Octave run with DL_TRACE (19998 objective calls) against JDyn's _OBJ_TRACE: first 2651 calls identical, call 2652 (stage 3)
candidate x differs in the last bits: hssmc's own arithmetic. Fix (Octave mode, src/smc.jl): glibc exp/log, sequential sums,
`weights.^2` as products, mu = dgemv, R = z*(z'.*w) by reference dgemm, chol(R,'lower') by reference dpotrf 'L', RR*randn by
dgemv, tempering schedule with Octave's elem_xpow; tempered_likelihood's prior is `Prior.density` (@dprior/density.m: uniform
first as -sum(log(p4-p3)), then normal, gamma, beta, ig1, ig2, Weibull) = new `dprior_logpdf` (src/priors.jl), not priordens.
After: all 19998 calls identical. Then the not-produced dr/Smoother rows: Dynare runs the frequentist smoother at the posterior
mean after SMC too (dynare_estimation_1.m: the same test as for MCMC, SMC keeps mh_replic's default); JDyn ran it only with
`smoother`. Fix in results_estimation.jl. Acceptance: both wrong -> match. Test: test_fidelity5.jl item 2 (small hssmc,
steps 8 / lambda 4 / 200 particles: MarginalDensity, posterior mean and a smoothed value bit-equal to Octave).
pydyn's other sources (residuals from generated m-files, posterior_moments mean/var) were not needed for these files.

## Item 3: estimation/fs2000_init_from_previous -- DONE (partial: only convergence.raftery_lewis, ports5's)
NB the plain reference (accept_ref) failed in Octave (no history file); the comparator uses the replay recording's run
(accept_ref_replay, randg replayed); run the id with `--all`. The entry's setup re-runs estimation/fs2000 first.
Port (posterior_sampler_initialization.m): `_previous_mcmc_init` (src/mcmc_stage.jl) reads the earlier record (last history file of
`<directory>/metropolis`, or the `record` file), the earlier `prior/definition.mat` (names), places LastParameters on the common
parameters, marks new/out-of-bounds ones; `sample_mcmc(...; init_prev)` takes Case 1 (re-seeded global stream, Prior.draw /
rand_multivariate_normal candidate, only the new parameters replaced, objective at ix2) and starts the chains from record0.LastSeeds;
metropolis.log gets Dynare's "Loading initial values from previous MH" lines. The options are honoured (option_policy, estimation.jl).
Needed too: set_prior.m writes `<fname>/prior/definition.mat` at every estimation (JDyn wrote it only for `prior`/prior statistics).
Then two slice-sampler gaps (also in estimation/slice/fs2000_slice_use_prior): (a) oo_.posterior.optimization.{mode,Variance,log_density}
= [] (check_posterior_sampler_options.m sets mh_posterior_mode_estimation for slice without slice_initialize_with_mode);
(b) mcmc_diagnostics.m computes Geweke for slice at any number of draws (others only above 2000). Brooks-Gelman for slice below 2000
draws (Origin 1) is still not computed (figures only, no oo_ field).
Result: posterior means, MHM, Geweke equal to the reference (bit-equal values printed); acceptance port-error -> partial
(convergence.raftery_lewis only). fs2000_slice_use_prior: posterior.optimization and convergence.geweke now match; left
raftery_lewis (ports5) and TracePlot .tex files (graphics). Regression: slice/bf, MH_recover/fs2000_slice_recover still match.
Test: test_fidelity5.jl item 3 (AR(1) estimated twice, second from the first's MCMC: posterior means bit-equal to Octave).
Believed Dynare bug (decision for Jacob, not registered): posterior_sampler_initialization.m:316
`record.InitialSeeds.algo = record0.InitialSeeds.algo;` assigns a field of a 1 x nblck struct array without an index: with
mh_nblck > 1 Dynare 7.2 stops ("invalid dot name structure assignment because the structure array is empty"; checked in Octave
8.4 with a two-chain run). JDyn runs multiple chains (record.InitialSeeds = record0.LastSeeds per chain).
MH_recover files: all match except fs2000_recover_2 (raftery_lewis only, ports5's).

## Extra (item 1 family): examples/occbin/rbc_occbin -- DONE (match)
`occbin_solver` writes `[oo_.dr, oo_.occbin.simul] = occbin.solver(...)`: oo_.dr is resol's first-order rule of the reference regime;
JDyn wrote no oo_.dr. Fix in occbin_solver! (src/results.jl). Acceptance partial -> match; borrcon, borrcon_0_std_shocks still match.

## Item 4: raftery_lewis rows (Gali_2015 both, fs2000_kalman_initial) -- resolved by ports5 (nothing left for fidelity5)
After merging origin/main 815a74c (ports5): Gali_2015, examples/estimation/gali_2015, fs2000_kalman_initial, fs2000_init_from_previous,
MH_recover/fs2000_recover_2 all match.

## Item 5: ispd / Octave's inv rules -- not done
No file compared this round reached them (no trace led there); left as before.

## Item 6: wrong files of accept_main_787d_rng
All fixed by fidelity4/ports4/ports5/fidelity5 except optimizers/fs2000_3 (analytic derivation: decision for Jacob) and
deterministic_simulations/pfwee_learnt_in_dseries (pf class, ports5's area). Remaining partials are TeX/graphics files, the excluded
BVAR toolbox and pruned.* of AnSchorfheide_pruned_state_space (not wrong files).

## Full suite (head 45ac92e + this log): all passed, SUITE-RC 0 (/tmp/fid5-suite.log)

## Post-merge check (after merging origin/main 815a74c, single ids)
match: occbin/filter/NKM_0_std_shocks, estimation/hssmc/dsge_base_hssmc, particle/dsge_base_HSSMC, estimation/fs2000_init_from_previous,
estimation/system_prior_restriction/Gali_2015, examples/estimation/gali_2015, kalman_initial_state/fs2000_kalman_initial,
estimation/MH_recover/fs2000_recover_2.

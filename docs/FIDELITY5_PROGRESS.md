# fidelity5 progress log (branch fidelity5 from main 65f91e3)

Standard (Jacob): no difference is accepted as noise without the first divergence found by a call-by-call trace from identical
inputs, then a fix or a replay proof naming the diverging operation; no tolerance relaxed.
Scratch: /tmp/fid5w (Octave traced runs via /tmp/fid5w/octrun.sh = fid4's, using fid3's traced dsge_likelihood in /tmp/fid4w/dyn).
Single-id acceptance: /tmp/fid5acc.sh <ids> (ACCEPT_TAG=fid5, out /home/claude/accept_fid5); rows: python3 /tmp/fid5v.py <ids>.
Runner: /tmp/jr-fid5.

## Item 1: occbin/filter/NKM_0_std_shocks (occbin.smoother.* wrong) -- DONE (partial: only not-produced rows left)
Not the PKF: the file's second estimation uses the inversion filter as smoother (options_.occbin.smoother.inversion_filter = 1).
dynare_estimation_1.m / save_display_classical_smoother_results.m then write only oo_.occbin.smoother.regime_history (from
occbin.IVF_posterior) and the top-level oo_ fields (store_smoother_results.m); the rest of oo_.occbin.smoother (SmoothedVariables,
realtime_regime_history, T0, ...) stays the first estimation's piecewise Kalman smoother. JDyn replaced oo_.occbin.smoother with
the IVF results. evaluate_smoother.m (calib_smoother) writes only oo_.occbin.smoother.error_flag (1 for IVF codes 303/304/306).
Fix: `_store_occbin_smoother!` (src/occbin_estimation.jl) with `context` (:estimation / :evaluate from calib_smoother).
After: all compared occbin.smoother values match (so the first estimation's PKF smoother equals Octave's within rtol 1e-8: no
regime-tie divergence seen in this file). Left: not-produced rows occbin.linear_smoother.{epsilonhat,trend_coeff,aK,alphahat0},
occbin.smoother.aK. Test: test_occbin_estimation.jl (NKM testset, oo_ storage after PKF then IVF, and calib_smoother's).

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

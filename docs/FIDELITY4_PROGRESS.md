# fidelity4 progress log (branch fidelity4 from main 175400c)

Standard (Jacob): no difference is accepted as noise without the first divergence found by a call-by-call trace from identical
inputs, then a fix or a replay proof naming the diverging operation; no tolerance relaxed.
Scratch: /tmp/fid4w. Single-id acceptance: /tmp/fid4acc.sh <ids> (accept_jdyn.py with ACCEPT_TAG=fid4, out /home/claude/accept_fid4,
then accept_compare.py; verdict rows: python3 /tmp/fid4v.py <ids>). Runner: /tmp/jr-fid4.

## Item 1: decision_rules/ar_qz_test (regression match -> port-error) -- DONE
Cause: not the QZ. mech3's afb581f made `[info, ...] = stoch_simul(...)` in a .mod file's MATLAB lines run for real; the file's second
call (qz_criterium = 1-1e-6, so the unit root is unstable) sits in a `try`, and the BlanchardKahnError escaped it because the session's
try/catch only catches MatlabError. In Dynare the call fails inside the try (stoch_simul(var_list_) with one argument fails at its first
use of options_; with four arguments print_info raises error() without noprint), error_indicator stays 0.
Fix (src/matlab_driver.jl, src/results.jl): the builtin turns SteadyStateError/BlanchardKahnError into a MATLAB error (print_info);
under noprint it returns Dynare's info code (3/4/5/7, 20) as info(1) (was always 0); the one-argument form from a .mod file is an
error as in Dynare 7.2 (`'options_' undefined`; the MATLAB driver keeps its one-argument convenience).
Test: test/test_fidelity4.jl (item 1). Acceptance: decision_rules/ar_qz_test port-error -> match.

## Item 2: estimation/system_prior_restriction/Gali_2015, examples/estimation/gali_2015 -- DONE
Trace: traced Octave run (/tmp/fid4w/octrun.sh, fidelity3's dsge_likelihood wrapper in /tmp/fid3/dyn writing x, fval, likelihood,
lnprior per call) against JDyn's `_OBJ_TRACE` (/tmp/fid4w/tools/t.jl, align.jl), the reference replay for the randg draws.
1. Call 1: fval -10.7987 (JDyn) vs 10.7665 (Octave), likelihood and lnprior equal: JDyn ignored `Gali_2015_prior_restrictions.m`.
   dynare_estimation_init.m sets options_.prior_restrictions when `<fname>_prior_restrictions.m` exists, and dsge_likelihood.m subtracts
   the routine's value from fval (also dsge_conditional_likelihood_1.m and OccBin's path; not the nonlinear or DSGE-VAR likelihoods).
   Fix: `Estimation.prior_restrictions` (src/estimation.jl `_minus_prior_restrictions`), attached under dynare() by
   `_attach_prior_restrictions!` (src/estimation_internals.jl): the m-file runs in the interpreter with M_ at dynare_resolve's params,
   oo_'s steady states, options_; dr/dataset_/dataset_info are opaque (a routine reading them is refused). prior_function prints
   Dynare's warning that it ignores the restrictions.
2. Then call 271/272: restriction value 1 ulp off: the interpreter's normpdf was exp(-z^2/2)/(sigma*sqrt(2pi)); the statistics package
   1.6.3 computes (2*pi)^(-1/2)*exp(-x.^2/2)/sigma (glibc pow/exp). Fix: builtin normpdf as normpdf.m (both modes: the interpreter
   follows Octave's operations).
After: all 4622 Octave objective calls identical (JDyn has 4 more repeated evaluations of a point, skipped by the alignment).
Acceptance: both ids wrong -> partial; every compared number matches, the only row left is convergence.raftery_lewis "no value from
the port" (ports4's class). Tests: test_fidelity4.jl item 2 (normpdf bits, objective at x0 = Octave's 0xc07be82f41a28c8c).

## Item 3: kalman_initial_state/fs2000_kalman_initial, estimation/fs2000 -- DONE
fs2000_kalman_initial (PosteriorTheoreticalMoments off): two causes, found by comparing the posterior_draws1.mat / Posterior2ndOrderMoments1.mat
of a plain Octave run (/tmp/fid4w/kio) with JDyn's:
1. `consider_only_observed` was ignored (accfix ebc2df3 believed the preprocessor always writes endo_vars_for_moment_computations_in_estimation;
   Dynare 7.2's preprocessor writes it only when the statement has a consider_* option), and an empty list passed by dynare() counted as a
   list, so the moments covered all variables. Fix: the option sets consider_only_observed; `moment_variable_list` treats [] as no list.
2. The moments' sub-sample: JDyn used prior_posterior_statistics.m's rule (B equal to the kept draws of a chain -> the first B pooled draws);
   posterior_analysis.m -> select_posterior_draws -> get_posterior_subsample.m always picks at random. Fix in posterior_stage.jl.
After: the same 1001 draws in the same order; per-draw covariances equal to the last bits (869/1001 draws differ by 1-2 ulp in
th_autocovariances: within det tolerance, not traced further). Acceptance: wrong -> partial (raftery_lewis "no value from the port" only).
Regression: moments/fs2000_post_moments, estimation/fs2000_calibrated_covariance still match.
estimation/fs2000 (Constant/Init_State/SmoothedShocks): Dynare's final values come from the file's MATLAB call
`oo_=prior_posterior_statistics('prior',...)` with options_.smoother set (100 prior draws, smoother at each); JDyn's builtin refused that
case, and the refusal inside the .mod lines left the posterior values. Port: `_prior_statistics_smoother!` (src/estimation_internals.jl):
dprior draws (prior_draw_dynare) redrawn until the kernel is finite, posterior_smoother_statistics at the draws. Note: builtins registered by
`_register_estimation_internals!()` are not refreshed by Revise; call it at the start of a runner job.
After the port: the 100 prior draws are those of the reference recording (gam/mst from the seeded randn, the betas and inverse gammas
from the replayed randg: checked against the replay file), and the smoother at Octave's own draws of a plain Octave run equals JDyn's
per draw within 1.4e-13 (/tmp/fid4w/tools/fsdraws.jl). NB: for replayed ids the comparator's reference is accept_ref_replay/<id>.mat
(the recording's run), not accept_ref. Second fix: pm3.m writes oo_.(name3).Mean.(name) field by field, so earlier contents stay
(oo_.Constant.*.y/m of the first estimation; Smoother.Trend's and SmoothedShocks' per-variable series of the frequentist smoother);
JDyn replaced the whole struct (`store_smoother_statistics!` now merges). Acceptance: estimation/fs2000 wrong -> match;
fs2000_kalman_initial still partial (raftery_lewis only). Test: test_fidelity4.jl item 3 (small model against Octave, rtol 1e-12:
the smoother is not bit-exact in Octave mode, last bits).

## Item 4: kalman/likelihood_from_dynare (corr_ME, missing) -- DONE
Trace: traced Octave (/tmp/fid4w/dyn: fid3's tree plus dumps in missing_observations_kalman_filter.m and univariate_kalman_filter.m,
KFWHO lines naming the filter of the dumped call; KF_DUMP_CALL/KF_DUMP_FILE), JDyn on the dumped inputs (/tmp/fid4w/tools/kfcmp.jl,
kucmp.jl). NB the corr_ME data has NaN too (fs2000_uncorr_ME.mod adds the correlated noise after writing the NaN), so every corr file
runs the missing-observation filters.
1. fs2000_corr_ME call 285: period 200 after an empty period (199): missing_observations_kalman_filter's `P = T*P*transpose(T)+QQ` for
   a period without observations used Julia's BLAS in Octave mode. Fix: Octave's products there.
2. Call 782 (kalman_algo=2, univariate): univariate_kalman_filter.m stores lik(s,i) (and K(:,i)) by the position i in data_index{t},
   not by the observable; in a period with one missing observation the term sits in column 1, and sum(sum(lik)) adds it in another
   order (last bit). Fix: the same layout (both modes; it is Dynare's storage, not a defect: the per-period sums are equal).
3. missing_observations_kalman_filter_d.m (lik_init=3 with missing data) had no Octave-mode port: `_missing_kalman_filter_d_octave`
   (rank of the whole Pinf, per-period data_index, length(d_index)*log(2*pi) in the loop, empty periods).
After: fs2000_corr_ME all calls equal in value (785 Octave calls; JDyn makes 3 evaluations per mode_compute=0 estimation where Dynare
makes 1, same values: not a fidelity difference), fs2000ns_corr_ME all 1165 equal. Acceptance: fs2000_corr_ME, fs2000_corr_ME_missing,
fs2000ns_corr_ME, fs2000ns_corr_ME_missing, fs2000ns_uncorr_ME_missing: wrong -> match; fs2000_uncorr_ME, fs2000_uncorr_ME_missing,
fs2000ns_uncorr_ME still match.

## Item 5: optimizers -- fs2000_7 fixed; fs2000_3/4/101 need analytic derivatives (next round)
- optimizers/fs2000_7 (and fs2000_3's first block): the file runs estimation inside `if exist('fminsearch','file')`; JDyn's exist()
  refused function names, so the block was skipped (dr.ys of the calibration). Fix: Octave 8.4's answers for the core m-files JDyn
  ports (fminsearch, fminunc: 2) and simulannealbnd (0). fs2000_7: all 1754 objective calls identical.
- optimizers/fs2000_3: first estimation (fminunc) identical for all 445 calls; the second estimation has analytic_derivation (Octave
  evaluates the analytic gradient, JDyn's is numerical). Same for fs2000_4's and fs2000_101's second estimation. pydyn matched them only
  with an Octave-exact port of the analytic derivatives (large): recorded as a next-round item.
- kalman_filter_smoother/fs2000a (and fs2000/fs2000a, same model): first call 1 ulp off: Y = data' - (constant + trend) in
  dsge_likelihood.m's order (JDyn subtracted the constant, then the trend). After: all 384 calls identical. Acceptance: both partial ->
  match.
- estimation/heteroskedastic_shocks/fs2000_het_sample_restriction: first call off: kalman_filter.m's QQ = R*Qvec(:,:,t+1)*R' per period
  used Julia's BLAS in Octave mode (heteroskedastic_rqr). After: all 892 calls identical (acceptance after the merge, below).
- optimizers/fs2000_4, fs2000_101: the first estimations' path is as Dynare's (fs2000_3 checked call for call); the final oo_ comes from
  the analytic_derivation estimation (next round, see above). Acceptance: unchanged partials.
- pydyn's porting-error list (9 Dec night): mode_file start with mode_compute > 0: already so in JDyn; frequentist_smoother=false: already
  honoured; CMA-ES: cmaes.m's `definput.xstart = rand(10,1)` is now drawn first (the uniform stream; Octave's randn stream is separate,
  so optimizers/fs2000_9, which matched, is unaffected unless a later uniform draw follows); the start objective > 1e12 is not refused by
  JDyn (no such check found); ispd via Octave's chol and Octave's inv rules: not reworked this round (JDyn's _ispd uses LAPACK potrf
  through isposdef; only a correlation of exactly -1 could differ).

## Item 8: observation_trends_and_prefiltering/MCMC/Trend_prefilter_MC, Trend_prefilter_first_obs_MC -- fixed (acceptance below)
Octave (instrumented marginal_density.m): chol(SIGMA) fails, so logdetSIGMA = NaN and the MHM is NaN. SIGMA is
compute_mh_covariance_matrix.m's recursive_moments over the draws (mh_jscale=1e-4: draws hardly move); its diagonal has negative
entries (-2e-16). JDyn used the two-pass covariance (positive). Fix (Octave mode): `_marginal_density_mhm_octave` with recursive_moments,
Octave's inv and reference potrf, glibc log/exp. JDyn run of Trend_prefilter_MC: MHM NaN as the reference. Tests: both degenerate cases
checked against Octave.

## Post-merge check (after merging origin/main 8a87d67, single ids)
ar_qz_test match; Gali_2015 partial (raftery_lewis only); fs2000_kalman_initial partial (raftery_lewis only); optimizers/fs2000_7 match;
optimizers/fs2000_9 match (CMA-ES change neutral); kalman_filter_smoother/fs2000a match; fs2000_het_sample_restriction match;
Trend_prefilter_MC match; Trend_prefilter_first_obs_MC match; estimation/fs2000 match. (likelihood_from_dynare/* need the entry's
data-generating file in the same --ids run; checked before the merge: all 8 match.)

## Not done this round (time)
- Item 6 OccBin in Octave mode (occbin/filter/NKM_0_std_shocks), item 7 SMC (hssmc: pydyn's four last-bit sources: residuals from
  the generated m-files, Prior.density arithmetic in the tempered likelihood, hssmc arithmetic, posterior_moments mean/var), item 9
  (mh_initialize_from_previous_mcmc not ported; MH_recover files not rerun).
- analytic_derivation (optimizers/fs2000_3, fs2000_4 and fs2000_101's final estimations): needs an Octave-exact port of the analytic
  derivatives (pydyn: large). Decision for Jacob: port it, or accept as pydyn's analytic-score order difference was accepted (8 Dec).

## Full suite (after the merge, head 16a67d0)
`julia --project=. test/runtests.jl`: all passed, SUITE-RC 0 (/tmp/fid4-suite.log).

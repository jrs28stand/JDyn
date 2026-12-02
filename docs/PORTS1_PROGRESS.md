# ports1 progress log

Branch `ports1` (from main de7a168). Items in the order of the brief; update after each push. Machine restarts: resume from the
"State" line of the last item.

## Item 1: filter_initial_state with the diffuse filter  (DONE, see verdicts below)
- src/smoother.jl: in the multivariate diffuse step Dynare's `missing_DiffuseKalmanSmootherH1_Z.m` does `a(:,1) = T*a(:,1)`, and
  `DsgeSmoother.m` already hands it `T*a0`: T twice (first forecast T T a0, period-0 state T a0 for Init_State). Corrected by default
  (the step gets a0: forecast T a0, period-0 state a0); `replicate_dynare_bugs=true` reproduces Dynare (the old behaviour, and the warning is gone).
  The univariate diffuse smoother never applied T to the state, so only its period-0 centring changes (a0 instead of T a0).
- The likelihood (src/estimation.jl) still refuses `filter_initial_state` with lik_init=3: not part of this item (Dynare's diffuse likelihood path is a different code route).
- test/acceptance/accept_worker.jl: env `JDYN_ACCEPT_REPLICATE_BUGS=1` runs the file with replicate_dynare_bugs=true.
- README: new section "Dynare bugs JDyn corrects".
- test/test_ports1.jl: unit test on sd_ur.mod plus a filter_initial_state block (algo 3 and 4: corrected satisfies the transition identity and
  agrees between algorithms; replicate reproduces the broken identity).

## Item 2: WeakKeyDict audit
Probe (a model + Occbin built, caches populated, dropped, `GC.gc(true)` x3, WeakRef checked):
| cache | leaked? |
|---|---|
| _OBC_CACHE (and _OBC_CONS_CACHE) | no |
| _RULE_TRIES | no |
| _CONDITION_CACHE | no |
| _STREAMS | no |
| _REGIME_SETUP | no (named tuple of arrays) |
| _REGIME_CACHE | YES: `RegimeOBC.ob` is a strong field of the cached value |
| _OBC_HO_CACHE | YES: the cached `obc_ho` / `obc_ho_regime` objects hold `ob` |
Fix: those two caches live in a new field `Occbin.extra::Dict{Symbol,Any}` (collected with the object); results unchanged.
Test: test/test_ports1.jl "caches keyed weakly release their keys".

### Item 1 and 2 acceptance verdicts (accept_ports_files; run `--only kalman_initial_state/fs2000_smoother_only kalman_initial_state/fs2000_ns_smoother --force`)
| file | baseline de7a (follows Dynare) | default now | with replicate_dynare_bugs (`JDYN_ACCEPT_REPLICATE_BUGS=1`) |
|---|---|---|---|
| fs2000_smoother_only_initial_state | match | wrong: Init_State centred on a0, not T a0 (Dynare bug corrected; Init_State.W 6.5e-4 etc.) | match |
| fs2000_ns_smoother_only_initial_state | wrong (Init_State.e 9.4e-6, W 3.5e-5, ... Y_obs 8e-4) | wrong, different numbers (W 6.2e-4: the Dynare bug corrected) | wrong, identical to the baseline: a separate pre-existing cause in the ns file's diffuse univariate Init_State (cause not found; all other smoother fields match) |
`dynare(file; replicate_dynare_bugs=true)` is new (sets options_.replicate_dynare_bugs before the file runs).
Suite subset (test_smoother, test_obc, test_obc_regime_ho, test_ports1) passes.

## Item 3: complex standard deviations  (DONE)
- src/estimation.jl: `ModeResult.inv_hessian_dyn` (Dynare's invhess where it is not usable as a covariance: a negative diagonal element of
  the inverse, or of the Hessian), `dynare_inverse_hessian` (hsd = sqrt(diag(hh)) complex for a negative diagonal element; Dynare's
  `hsd*hsd'` with the conjugate transpose, so for an imaginary hsd it is not the inverse of hh: reproduced as written), `dynare_std`
  (sqrt in complex arithmetic, real where the imaginary part is zero), `_set_inv_hessian!` (add_hessian! and mode_from_file).
  `mode.inv_hessian` stays `nothing` there (samplers cannot use it); Laplace stays NaN (Dynare: not ispd).
- src/results_estimation.jl: `oo_.posterior.optimization.Variance` and `oo_.<posterior|mle>_std_at_mode` hold the values (the acceptance worker already saves complex).
- Trend_* ML files (accept_ports_files, `--only observation_trends_and_prefiltering/ML/`, jobs 1):
  before: all 9 wrong with "finite in one program, NaN/Inf in the other" on g_y, g_p, rho_*, const_*; after: the std fields match
  (g_y = 7.1907283278e-11i against the reference's 7.190728327775e-11i), Trend_no_prefilter_selected_var now matches; the others
  keep rho_p std 2e-10..3e-10 (finite-difference Hessian noise, known class) and `forecast.HPDinf/HPDsup` differences (1.0-3.0;
  not touched by this item, the mean forecast matches: a draw-order difference of the forecast simulation, to investigate).
- Follow-up: the estimation's `forecast=` call did not pass `replicate_dynare_bugs` to `forecast` (src/results_estimation.jl); it does now.
  With `JDYN_ACCEPT_REPLICATE_BUGS=1`, the ML Trend_* files: 7 of 9 match; Trend_loglinear_prefilter_first_obs and Trend_prefilter_first_obs
  differ only in the rho_p standard deviation by 2.45e-10 absolute (2.7e-8 relative; finite-difference Hessian noise, optimiser/Hessian
  domain of the fidelity branch). By default the 8 other files stay "wrong" on forecast.HPDinf/HPDsup only: Dynare's interval omits the
  trend/mean that its Mean forecast adds (a Dynare defect corrected by default since forecast.jl, README list: add to known quirks).
- README corrected-bugs list: add "forecast HPD intervals with prefilter / observation_trends" and "complex standard deviations" is not a bug (reproduced).

## Item 4: Dynare's MCMC files and mh_recover  (core DONE; posterior_draws files open)
- New: src/matv5.jl (ordered MAT level-5 writer), src/mh_session.jl (chain/history files, metropolis.log, CutSample, load_mh_file,
  mh_recover as Dynare recovers, InefficiencyFactorsPerBlock), `delete` builtin for the interpreter, sampler snapshots of the Octave
  generator states (src/mcmc_driver.jl `snapshots`), `MHRecord` with `keeped` / `inefficiency`. docs/MH_FILES.md.
- Validation against pydyn's Octave run (mhf.mod: 19 draws, load_mh_file 22, mh_recover 41; files of 10 draws): with
  `replicate_dynare_bugs=true` all 13 `.mat` files equal Octave's (rtol 1e-9) and metropolis.log has 0 differing lines (dates masked).
  By default only `record.FunctionEvalPerIteration` of history_1/2 differs: Dynare bug (a) corrected.
- Bug (b) GetPosteriorMeanVariance one-draw `sum(x2)'` scalar: `_mh_mean_variance(mc; maxbytes, bugs)`, chunking by the real
  MaxNumberOfBytes (was 1e8 fixed). Corrected by default, reproduced with replicate. README list updated. Unit tests in test_ports1.jl.
- Open: `_posterior_draws<k>.mat` writer (pdraws with the decision rules of each draw, estim_params_ is opaque in JDyn) and with it bug (c)
  (select_posterior_draws `pdraws(i,1)`) and `set_parameters_locally`; the mhf.mod tail (`par=load(..._posterior_draws1)`) therefore still refuses.
  `mh_store_inefficiency!` is not yet called from the convergence diagnostics.
- estimation/MH_recover acceptance (accept_ports_files, jobs 1): fs2000_recover and fs2000_recover_tarb now RUN (were refusals), including the .mod
  files' own checks (unaffected chains and files equal after mh_recover). Verdict wrong, cause proven: the first estimation's mode comes from the
  default optimiser (csminwel, fidelity branch): posterior_mode differs from the reference at 1e-5..6e-4 relative (rho 0.31402 vs 0.31339), so the chains
  start elsewhere and every later quantity (posterior_mean, dr at the last draw, ys 2.6) differs. fs2000_recover_2 and _3 were interrupted by the
  coordinator's memory request (acceptance runs suspended): to be rerun.

## Item 5: record-and-replay of unseeded Octave generators  (DONE, test mode only)
- src/replay.jl: `ReplayRecording` (pydyn's JSON-lines format, tools/replay_octave of pydyn records it), `replay_randg`, `replay_rande`,
  `replay_activate/deactivate/using`, env `JDYN_REPLAY_FILE`; `gamrnd`, `betarnd`, `wblrnd` as the statistics package reaches randg / rande.
  Never on by default; a call that differs from the recording (function, argument values/shapes, exhausted) throws `ReplayError`.
- The interpreter's `gamrnd/betarnd/wblrnd` work only while a recording is active (otherwise the old refusal).
- Acceptance worker: `JDYN_ACCEPT_REPLAY_DIR=<dir>` activates `<dir>/<mod name>.replay.txt` per test. Test: test_ports1.jl (data/replay_prior_t2.txt from pydyn).
- Open for item 7: the draws of a prior sampler use these generators once `prior_sampler` exists.

## Item 6: lyapunov_fp persistent warm start  (SKIPPED here: the change is in the fidelity agent's file)
- Dynare's `lyapunov_symm(method=3)` keeps `X` and `method1` across calls (first call 2000 iterations from X=b, later calls 300 from the last
  solution, switch to Schur for good when not converged). JDyn already has that for the optimal-policy path (src/optimal_policy.jl
  `lyapunov_symm` method 3). The estimation path (likelihood / `compute_Pinf_Pstar`) computes Pstar inside src/kalman.jl, which I must not touch,
  and `lyapunov_fp` / `lyapunov_fixed_point_tol` stay in option_policy `ALWAYS_REFUSED` for estimation. To do: route kalman.jl's Pstar through a
  shared persistent solver (a `Ref` state next to the one in optimal_policy.jl) and drop the two names from ALWAYS_REFUSED.

## Item 8: solve_algo=2  (DONE, acceptance check pending)
- src/steady_algos.jl: `_lnsrch1`, `_dynare_solve1` (solve1.m / lnsrch1.m); src/steady.jl: `_dynare_solve` runs solve1 on each Dulmage-Mendelsohn
  block and on the full problem for `algo == 2` (dynare_solve.m, `ismember(solve_algo,[2,4])`), `steady_state` honours `solve_algo=2`, `_solve_static`
  takes the explicit path (no polishing, no fallback) as for 9/13/14. Test: test_ports1.jl. block_bytecode/ireland (`steady(solve_algo=2)`): steady state
  7.993317145 vs reference 7.99331715 (algo 4 gave 7.993317005): closer, final verdict to be taken by the sweep.

## Items 7, 9, 10: NOT DONE in this session
- Item 7 (`prior` sub-commands, `prior_sampler`, `oo_.PriorTheoreticalMoments`): pydyn's version is results_prior.py (~400 lines: prior definition file, draws
  with the decision rules, moments of the draws, posterior_draws-style files) and needs the `estim_params_` / decision-rule-per-draw pieces that are also
  missing for `_posterior_draws<k>.mat`. Building blocks now present: replay.jl (gamrnd/betarnd/wblrnd on recordings, item 5), matv5.jl (ordered MAT writer).
- Item 9 (`shock_paths` expression form): needs the pfwee machinery of learnt_in / `prev.` / `self.` / `initval.` references over dates and dseries, evaluated by
  running the preprocessor's `+<fname>/shock_paths_N.m` functions; the three files (ramst_shock_paths, _pfwee, _controlled) still refuse as before.
- Item 10 (`dyn_second_order_solver.m`): not started.

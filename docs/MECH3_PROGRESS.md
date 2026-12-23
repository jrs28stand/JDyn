# mech3 progress log

Branch `mech3` (from main b29eb13). Part A mechanical fidelity, Part B ports. Tests: test/test_mech3.jl.

## A1 vector norm  (DONE)
`_onorm` (liboctave norm_accumulator_2) was already bit-exact (0 differences in 20,000 random vectors against Octave 8.4; Julia's `^2`
is x*x). It now writes `r*r` explicitly. The Julia `norm` (a different scaling) differs from Octave's in 40 % of random vectors: the Octave-path
callers that used it now use `_vnorm` (= `_onorm` for vectors): steady.jl (dogleg / trust region), steady_algos.jl, extended_path.jl,
occbin_filter.jl (csolve), kalman.jl (the diffuse `norm(QT*ST) < 1e-8` tests), perfect_foresight.jl (lmmcp), optimal_policy.jl, samplers.jl
(multimodal directions); the interpreter's `norm(v)`, `norm(v,2)` and `norm(A,'fro')` too. Not touched: obc*.jl (not Dynare code),
the Julia-only linear solvers of perfect_foresight.jl.

## A2 glibc scalar functions  (DONE)
The interpreter (hence parameter expressions, `filter_initial_state`, `observation_trends` coefficients, any .m function such as
fsdat_simul_logged.m) now uses glibc `exp`, `log`, `log2`, `log10` and `pow` as Octave does, and Octave's `elem_xpow` rule: an array `.^ 2`
is x.*x, `.^ -1` is 1./x, every scalar power (also `x^2`) is `pow`. Also: dseries `log`/`exp`, `logdata` (log of the data under
loglinear), `filter_initial_state` under loglinear. No measurable cost (a ccall per element; the model functions already did this).
Evidence (test_mech3.jl, 4,000 values from Octave 8.4): Julia's own functions differ from Octave's in 45 of exp, 3 of log, **751 of log10**,
42 of x.^y, 3 of x^2; all equal now.

## A5 silently ignored options  (DONE)
- `lyapunov=doubling` / `square_root_solver` were accepted as harmless in `estimation` and run as Schur. Now honoured (likelihood Pstar and
  the estimation-driven smoother): `lyapunov_solver` (src/octave_mode.jl) in Dynare's precedence. Doubling = the disclyap_fast MEX file's operations
  (dgemm, dgemm beta=1, maxval, exit test after the first sweep; Octave mode); square root = `R*chol(Q,'lower')`, SLICOT SB03OD from the
  system libslicot (dlmopen with the reference LAPACK), `P = R_P'*R_P`. `lyapunov_doubling_tol` honoured. `lyapunov_fp` stays refused.
  Evidence (test_mech3.jl): disclyap_fast_octave and lyapunov_srs equal Octave's `disclyap_fast` / `dlyapchol` bit for bit on 3 random systems;
  the log posterior of Dynare's fs2000_lyap runs (doubling and srs) evaluated at Dynare's own mode equals Dynare's log_density exactly (diff 0.0).
  Not equal: the csminwel end point (1e-5 relative) - optimiser end point, not the Lyapunov solve.
- `markowitz` in `steady` / `check` (read only by Dynare's bytecode sparse solver, solve_algo=5, which JDyn does not run): any value other than
  the default 0.5 is refused (it moves Octave's steady state by 1.2e-13).
- Duplicate `_glog10` removed from solvopt_dynare.jl (octave_arith.jl has it; duplicate methods break precompilation).

## A3 replay of Octave's randg draws  (partly done)
`prior_draw` (samplers.jl: prior_posterior_function, slice use_prior_draws, chain starting points, SMC particles, identification) now calls
`prior_draw_dynare` (@dprior/draw.m's call order and shapes: gamma, then beta as two randg calls a, b, inverse gamma 1/2, Weibull) whenever a
recording is active; without one the inverse-CDF draw is kept. Acceptance, single files, Octave mode + Octave draws + bugs replicated
(`JDYN_ACCEPT_RNG=octave JDYN_OCTAVE_EXACT=1`; the first run of this item lacked those two and is not comparable):
- prior_posterior_function/fs2000_prior_posterior_function: wrong (1.5e-2) -> **match**.
- estimation/slice/fs2000_slice_use_prior: wrong -> only `dr.eigval` 0.41 left, the class of "prior quantiles not yet Octave's" (the
  Opus agent's item: gaminv/betainv/norminv of the truncated prior bounds).
- examples/estimation/gali_2015: JDyn's `sim_data` is bit-identical to Dynare's (max diff 0.0), the recording is consumed without a ReplayError, but
  `posterior.optimization.mode` still differs by 9.8e-2 (theta; nobs=100 newrat after the nobs=1 estimation) and dr.ghx 1.2: the mode, not
  the draws (an optimiser end point of the Hessian=... newrat on a nearly flat nobs=1 / diffuse likelihood; not traced here).
- estimation/fs2000: still `Constant.Mean.*` 5e-3 / 1.8e-2 (posterior smoothed constants over the chain's draws): not traced.
- estimation/fs2000_init_from_previous: not a port error of the replay: `mh_initialize_from_previous_mcmc` is refused (feature not implemented).
  It needs a port of posterior_sampler_initialization's previous-MCMC start; open.
- moments/fs2000_post_moments: see B1 (match).

## B2 bugs registered
- `mcmc-estimated-params-bounds` (Jacob, 8 Dec): sample_mcmc / sample_posterior use the prior support (`prior_bounds(prior, prior_trunc)`)
  unless `replicate_dynare_bugs` (then est.lb/est.ub, Dynare's stale `posterior_sampler_options.bounds`). Branch: `_sampler_default_bounds`
  (mcmc_driver.jl); warns only when the two differ. pydyn has not named it, id as proposed in the note.
- `gf-weight-floor` (Jacob, 8 Dec): gaussian_filter has no 1e-6 floor unless `replicate_dynare_bugs` (ParticleOptions.replicate_dynare_bugs, set
  from the model). The nonlinear-filter tests that compare with Dynare now replicate.
- `pm3-filtered-variables-step`, `pm3-k-step-ahead-variances` (pydyn's ids): posterior_smoother_statistics (the filtered one-step-ahead forecast is
  step 1, run as an extra step when 1 is not listed; the variances are the variances).
- `mcmc-jumping-covariance-file` (pydyn's id): the jumping covariance matrix of a file is the covariance (manual) unless replicated.
Tests that compare with Dynare's chains/statistics (test_samplers, test_posterior, test_nonlinear_estimation) pass `replicate_dynare_bugs=true`.
Not done, with the reason: `dsge-var-sample-size` (DSGE-VAR is the Opus agent's trace area), `posterior-measurement-error-cholesky`,
`check-calibrated-covariances-no-correlation`, `dynare-solve-block-columns`, `cvd-me-nodecomposition`, `particle-*` (not examined); `cycle-reduction-check`,
`csminwel-analytic-gradient`, `dseries-plot-xticks`, `ad-*` are not applicable (see PORTS2_PROGRESS.md).

## A4 mode_compute=0
The whole optimisation block is skipped (additional_optimizer_steps stay in options_); test in test/test_mech3.jl.

## B1 function form of stoch_simul from the .mod file's MATLAB lines
`[info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, var_list_)` now runs for real under `dynare()` (the builtin in matlab_driver.jl finds the
session's workspace via `_pf_host_ws`; while only loading, the statement is still skipped as before). The caller's M_/options_ copies go back
unchanged, oo_ as a copy. Two fixes it needed: a one-parameter or one-shock model's M_ fields come back from MATLAB as scalars (`_sync_model!`),
and `options_.varlist` (set by dynare_estimation.m to the checked list, so all endogenous variables under consider_all_endogenous) is now what
`compute_moments_varendo('prior', ...)` uses by default instead of varobs. moments/fs2000_post_moments: match (single run, Octave RNG and exact mode).
Tests: test_matlab, test_posterior, test_moments and test_mech3 pass.

## B3 partial-file worklist
Done (each checked by running the file's .mod in the dev runner against the reference's fields; the acceptance worker was not started again because of the memory rule, so the verdicts are for main to re-run):
- varexo_det with exo_det_length=0: dr.ghud{1} (and ghxud{1}, ghuud{1}, ghudud{1,1} at order 2) exist as in stochastic_solvers.m (varexo_det.jl, results.jl).
- Partial oo_.dr on a Blanchard-Kahn failure under noprint (example1_noprint): order_var, inv_order_var, state_var, empty ghx/ghu, eigval, sdim, edim
  (`_store_partial_dr!`). dr.ys is not written: the reference's is rounding noise (-2e-9) of a steady-state solve.
- (Superseded by the December 2026 review, S-J3: `check` changes `oo_.dr.eigval` only; the fields below come from `occbin_solver`.) `check` stores the whole first-order oo_.dr as resol does (occbin/model_borrcon/borrcon*, examples/occbin/rbc_occbin: ordering, ys, ghx, ghu, gx,
  Gy, sdim, edim now equal the reference's fields).
- SMC and mh_posterior_mode_estimation: oo_.posterior.optimization.{mode,Variance,log_density} = [] (particle/dsge_base_*).
- compute_moments_varendo('prior') takes options_.varlist = the estimation's checked list (consider_all_endogenous).
- Regression found and fixed on the way: posterior_smoother_statistics popped replicate_dynare_bugs from the smoother's options (lost the -Inf auxiliaries of
  test_parity2_results sm_ll_aux); the scalar-params guard in `_sync_model!` must not change the vector case.
Open: PosteriorIRF variable list, DSGE-VAR posterior_mode fields and Smoother.Trend length (90 vs 94), posterior smoother keeping a classical oo_.Smoother's
fields, SMC Smoother/dr output (dsge_base_HSSMC: the draws themselves differ, not a field list).

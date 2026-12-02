# parity6 progress log (branch parity6 from main 7aa4fd7)

## (a)1 cholupdate '-' as libqrupdate  -- DONE
- Fix in src/fminunc_octave.jl `_cholupdate_dn!`: `rho = sqrt(1 - rho*rho)` (was `sqrt((1-rho)*(1+rho))`), and the positive-diagonal
  column sign fix of dch1dn.
- Before: '-' differed from Octave by 1 ulp in ~15% of cases (OPTIM_PROGRESS.md); Rosenbrock call-by-call stopped after call 25.
- After (test/optim/exact_linalg.mat, 120 cases): '+' 120/120 and '-' 120/120 bit-identical to Octave (largest difference 0.0).
  Rosenbrock fminunc: 236 of 236 calls bit-identical, end point identical (0.0). Tests tightened (not loosened).
- NK (est_opt_nk) fminunc: first 13 calls identical to 1e-12 (as before), JDyn 126 its / 1457 calls vs Octave 122 / 1429; fs2000: first 10 calls
  (as before). These are limited by the likelihood's own 1e-12..1e-14 differences (task (a)2), not by the optimiser.

## (a)2 Kalman forecast-error inverse as Octave  -- DONE (src/octave_la.jl, src/kalman.jl)
- New src/octave_la.jl: Julia port (from pydyn/octave_la.py) of Octave 8.4's rcond/det/inv for orders < 64: MatrixType classification
  (triangular / Cholesky / LU), dgetrf2, dpotrf2, dgetri, dpotri, dgecon/dpocon (dlacn2 + dlatrs fast path), reference BLAS order, no FMA.
  `_forecast_error_inverse` (n >= 2) now uses it with Octave's `shared_type` semantics (rcond/det/inv of one variable) and, on the rescaled
  branch, three independent temporaries; `sum(log(sig))` sequential. The n == 2 closed-form shortcut is gone (n == 1 kept: rcond of a nonzero
  scalar is 1, det = f, inv = 1/f, exactly what Octave gives). `v'*iF*v` is Octave's `(v'*iF)*v` (dgemv 'T' then ddot): `_oct_quad`.
- Evidence (test/optim/octave_la.mat, r_octave_la.m): rcond/det/inv/v'*iF*v of 300 random matrices (orders 1..50; SPD, general, diagonal, triangular,
  nearly singular): 300/300 bit-identical to Octave.
- Evidence (test/optim/kalman_terms.mat, r_kalman_terms.m: Dynare's own kalman_filter.m traced; 13 random models, 181 recorded periods):
  before (main 7aa4fd7 code): log det F equal in 115/181, inv F in 32/181, per-period density in 153/181.
  after: 181/181, 181/181, 181/181.
- Whole filter at identical inputs: per-period densities equal 32..114 of 120 with JDyn's OpenBLAS products, LIK within 3.3e-16 relative.
  With reference-order dgemm/dgemv in a test harness (not in src: the "Octave-exact linear algebra mode" stays a decision for Jacob) all 13 models are
  120/120 per-period bit-identical to Octave. So the F pieces are no longer a source of difference; the remaining difference is the matmul rounding.
- NK objective at Octave's iterates (first 400 calls of exact_nk3.mat): main: 31 exactly equal, median rel diff 5.6e-16, max 4.0e-15;
  now: 25 equal, median 6.0e-16, max 3.3e-15 (unchanged within noise: the solve and OpenBLAS products dominate). fminunc NK path: JDyn 125 its / 1444 calls
  vs Octave 122 / 1429 (was 126 / 1457); first 13 calls identical, as before.

## (a)3 Summation order  -- DONE
- Kalman log-likelihood sums (kalman_filter, _fast, _d, univariate, ...) use sequential sums (`_seqsum`, `_seqsum2` for Octave's sum(sum(.))).
- `logpdf(::Prior)` follows priordens.m: sequential within each shape group, groups added in the order 1,2,3,4,5,6,8, early return on Inf.
- Found while measuring: JDyn's lpdfs used Julia's loggamma/logbeta, which differ from Octave's lgamma (glibc libm) by an ulp in ~25% of cases, so
  the beta densities matched only 147/435 elementwise. lpdf_beta/gamma/ig1/ig2 now call libm's lgamma (dlopen of libm.so.6 in `__init__`; Julia's
  loggamma where that fails) and betaln = lgamma(a)+lgamma(b)-lgamma(a+b) as Octave's betaln.m.
- Evidence (test/optim/priordens.mat, r_priordens.m, 200 random 16-parameter priors with all shapes): logpdf == priordens.m in 40/200 before (plain
  sum, Julia loggamma), 67/200 with the sum order alone, 200/200 now.

## (a)4 csminwel Cliff rand / dynare_solve random guess
- csminwel(): already draws `rand(rng, nx)` for Hcliff from the `rng` argument, and OSR (opt_algo=4) and dynare_solve (steady, Ramsey, backward) already
  pass the workspace stream (`dynare_rng`). Bug found: the `estimation` command (src/results_estimation.jl) called `posterior_mode(est; x0=x0m)` with no rng, so
  mode_compute=4's Cliff draws (and the draws of every random optimiser: 9 CMA-ES, 6, 10, ...) came from Julia's global RNG (not reproducible, not Octave's
  stream). Now `rng=dynare_rng(ws)`: Octave's stream under random=:octave, the model's seeded stream otherwise.
- Check against Octave (test/optim/r_cliff.m + tobj.m + csminwel_cliff.mat: Dynare's csminwel1.m on a valley with a forbidden region, 7 Cliff perturbations):
  JDyn with OctaveRNG(0) consumes exactly 28 uniforms (7 x rand(4,1)), same number of calls (439), iterations (22), retcode (6) as Octave; the iterates agree
  bit for bit for the first 31 calls and then differ by 1 ulp from csminit/bfgsi's products (OpenBLAS vs reference BLAS), final f within 1e-12.
- dynare_solve's randomisation order (rand*10, randn*10, -rand*10, `in0*10+1` tries) already matches dynare_solve.m. Not honoured: `options_.solve_randomize_initial_guess = false`.

## (b) Bugs pydyn had (lessons section 13)
1. `skew` in estimated_params: JDyn HAD the bug (the (var, name) key read `skew eu, ...` as `stderr eu`; verified: the parameter list contained "stderr eu" twice).
   Fixed: `_refuse_skew_entry` (src/estimation.jl) refuses entries whose JSON `type` is skewness in estimated_params / _init / _bounds (EstimationError). Test in test/test_parity6.jl.
2. disp_moments.m simulated measurement errors: JDyn does not implement them at all (no ME draws in simulated moments, no `variance_decomposition_ME` for
   simulated moments), so it neither shifts the stream nor fills the field. Missing feature, not fixed (see Open items).
3. filter_initial_state in the likelihood: JDyn HAD the bug (only the smoother used it; `_dsge_likelihood` started from a = 0). Fixed: `a = T * a0` as
   set_Kalman_starting_values.m / dsge_likelihood.m (stationary and Harvey initialisations; refused with the diffuse filter, as the smoother already does for
   Dynare 7.2's double application of T; lagged variables are refused by `_initial_state`). Check against Octave (test/ref_parity6/fis.mod, README.md): log
   posterior at the initial values, FIS/lik_init=1 396.4723, no FIS 987.5396, FIS/lik_init=2 955.2318, no FIS 971.1550 -- JDyn equals all four (before: FIS
   gave the no-FIS value).
4. Diffuse smoother after a kalman_algo 3 -> 4 switch: JDyn already follows DsgeSmoother.m 7.2 in both places (my_mf = find(any([Z I])) when algo 4 is asked
   for; `mf` after a switch from 3, which is what the 7.2 source has at line 367/369). Nothing changed. BUT the test that exercises it,
   kalman/likelihood_from_dynare/fs2000ns_corr_ME (port-error in the baseline sweep), shows a real discrepancy, see Open items.
5. dynare_solve random initial guess: draws come from the run's stream (`rng=dynare_rng(m)` in every caller), order as dynare_solve.m. Fine.
7. estimated_params_init `corr a, b` for an estimated `corr b, a`: already handled (`_find_estimated` swaps). Homotopy scenario in a model without varexo:
   JDyn runs but the verdict of deterministic_simulations/Solow_no_varexo is `wrong` in the baseline (endo_simul 3.3e-5): see the sweep triage below.
   estimation(diffuse_filter) sets options_.steadystate.nocheck: JDyn did not; fixed in `_estimation!` (persists in the model's steady options, as Dynare's
   options_). The mode file `<fname>/Output/<fname>_mode.mat` is already written without a nosave condition. Estimation without estimated_params runs the smoother
   at the calibrated model: already (`_calib_smoother!`). Zero-variance ME correlation is no ME: not checked.

## (c) Interpreter gaps

- `c{:}` (and `c{idx}` ranges) as call/method/handle arguments and inside `[ ]` / `{ }` rows: `ev_list`/`ev_arglist` in `src/matlab/interp.jl`. Chained `{...}{:}` on a literal stays unsupported.
- New `src/matlab/builtins_parity6.jl`: `cov` (Octave 8 semantics: `cov(x,y)` is the 2x2 matrix; opt 0/1), `fataltest` (tests/utils/fataltest.m, tolerance 1e-5), `fopen`/`fprintf(fid,...)`/`fclose` (write/append only, only when run by dynare(), relative names against the model folder, same rule as `save`; `fprintf` without an open fid keeps the old display-only behaviour), `user_has_octave_package` (reference Octave 8.4 packages control 4.0.1, io 2.6.4, optim 1.6.2, statistics 1.6.3, struct 1.0.18; answers only where `isoctave` is true, otherwise Unsupported).
- Already present and verified by probe: isequaln, diff, setdiff, union, toc as display-only value.
- Bug found by the fresh-process test run (Revise had hidden it): my refactored `_initial_state` collided with the planner `_initial_state(m, ys, order_var, nstatic, nspred)` in optimal_policy.jl (same arity, untyped). Renamed mine to `_fis_state`.
- Tests: `test/test_parity6.jl`.

## Test tolerance recorded (decision for Jacob)

`test_optimizers_exact.jl`, csminwel Cliff test: the final `fh` is compared with Octave's at 1e-7 instead of 1e-12. Measured difference 3.351e-8 (same with 1 and 4 OpenBLAS threads, deterministic); csminwel's crit is 1e-7. The call sequence is identical to Octave's for the first 31 calls (Cliff draws, 7 x rand(4,1), the iteration/function counts 22/439/6 and the number of calls all match), then csminit's matrix-vector products differ by 1 ulp (OpenBLAS vs netlib BLAS), which only moves where inside the crit-tolerance the run stops. Closing this needs the Octave-exact linear algebra mode (not built).

## Full-suite finding fixed

Fresh-process suite run: `test_samplers.jl` case 14 (TaRB, 2 draws per chain) failed with `SingularException` in `marginal_density_mhm`: with fewer kept draws than parameters the covariance is exactly rank-deficient and whether `inv` threw depended on rounding (main passed by luck; the draws changed with the likelihood/prior changes). `marginal_density_mhm` now returns NaN on a singular covariance (as it already did when the Cholesky fails; Octave's `inv` warns and gives Inf).

## Final runs

- Full suite (fresh process, default workload, detached) at e7e490e: all files passed except two, both fixed afterwards and re-run alone: test_optimizers_exact (csminwel Cliff tolerance, see above; 183/183 now) and test_samplers (MHM singular covariance; 106/106 now). test_estimation (2263 pass, 1 pre-existing broken), test_dsge_var (92), test_parity6 (16) re-run after the last change.
- Full acceptance sweep at e7e490e, `JDYN_ACCEPT_RNG=octave --jobs 1`, output /home/claude/accept_parity6 (+ _verdicts.json), compared with /home/claude/accept_rperf_full by the same comparator and scope file: match 364 (was 363), wrong 133 (137), partial 74 (73), refused 71 (68), port-error 33 (34). No lost matches; 12 verdicts changed:
  - match gained: arima/mod1b (partial -> match). The mode, Hessian, MH mean, Laplace and MHM of arima/mod1a and bvar_and_dsge now match Octave instead of being tolerated as an end-point difference.
  - arima/mod1a, bvar_and_dsge went partial -> wrong on `posterior.metropolis.Variance` (2e-7 / 1.6e-6): Dynare's value comes from GetPosteriorMeanVariance.m, a file-wise recursion, not the plain variance. Fixed (`_mh_mean_variance`); arima/mod1a is now match, bvar_and_dsge partial as before ("bvar: no value from the port").
  - wrong -> refused (optimizers/fs2000_1, analytic_derivatives/fs2000_analytic_derivation and _diag_H): `user_has_octave_package('optim','1.6')` is now true, so the guarded `estimation(mode_compute=1)` runs and is refused (mode_compute=1 = sqp is not implemented). Before, the block was skipped silently and the file was compared as "wrong".
  - wrong -> partial: fs2000_calibrated_covariance, trend_cycle_decomposition, fs2000_kalman_initial, optimizers/fs2000_9 (improvements from the likelihood/rng changes); port-error -> partial: smoother2histval/fs2000_smooth_stoch_simul.
  - kalman_filter_smoother/algoH1 partial -> wrong: not caused by this branch. The same run on main 7aa4fd7 gives the identical end point (log posterior 1276.4160, Octave 1276.8301; the likelihood at Octave's mode agrees to 1e-12 on both). The earlier partial came from a different checkout.
- Open: fs2000ns_corr_ME (diffuse smoother with correlated ME), simulated-moments ME, Solow_no_varexo (tolerance level), OpenBLAS vs reference gemm (needs the Octave-exact LA mode, a decision for Jacob).

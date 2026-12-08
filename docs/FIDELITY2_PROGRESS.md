# fidelity2 progress log (branch fidelity2 from main c30b754)

Standard (Jacob): no difference is accepted as noise without the first divergence found by a call-by-call trace from identical inputs,
then either a fix or a replay proof naming the diverging operation; no tolerance relaxed on a noise argument.
Scratch: /tmp/fid2 (Octave: a copy of Dynare 7.2's matlab tree in /tmp/fid2/dyn/matlab with traced routines; the rest symlinked).

## Item 1: pol_osr (and the other OSR files) -- DONE in Octave mode
Harness: /tmp/fid2/dyn/matlab/+osr/objective.m wrapped to append every call's x and loss (hex) to $OSR_TRACE;
get_variance_of_endogenous_variables.m saves its stages (ghx, ghu, A, B, B*Sigma_e*B', vx, u, products, vx1) at the calls listed in
$OSR_DUMP; /tmp/fid2/oct_osr.sh <case>. JDyn: new hook `JDyn._OSR_TRACE[]` (src/optimal_policy.jl, called after every OSR objective
evaluation); /tmp/fid2/run_path.jl aligns the two traces call by call.
- pol_osr, Octave: 225 calls, 30 iterations, f 0.4269195751576791 (= the reference store).
- JDyn's objective at Octave's 225 points: default mode differs at 217 (first: call 1, x0, 4.6e-15 relative); Octave mode at 14
  (first: call 46, 2e-16). Stage dump at call 46 (Octave mode): ghx, ghu, A, B, B*Sigma_e*B' identical; vx (the Lyapunov solution)
  differs in 2 of 4 entries from identical inputs. Cause: `variance_of_endogenous_variables` called moments.jl's `lyapunov_symm`
  (Julia's schur/ordschur, OpenBLAS products), which Octave mode did not cover, and its products used OpenBLAS.
- Fix (Octave mode): `lyapunov_symm` dispatches to the Octave-mode port (new `lyapunov_symm_octave_xu`, which also returns u, the
  Schur vectors of the unit roots); the products (B*Sigma_e)*B', ghx*u, (ghx*vx)*ghx' + (ghu*Sigma_e)*ghu' are Octave's xgemm
  (`omtimes`). After: JDyn's objective = Octave's at all 225 points; JDyn's own csminwel run makes Octave's 225 calls to the last bit
  (x and f), end point identical (relative difference 0.0; iterations 30, funcCount 224 = Dynare's).
- Default mode, for the record: first divergence at call 1, the decision rules (ghx 5 of 6 entries, up to 7.8e-16; JDyn's default
  first-order solver), which Octave mode replaces (dyn_first_order_solver.m port): end point 3.2e-6 relative from Dynare's.
- The other OSR files traced the same way (the test tolerances were 1e-6, 1e-10 and 0.02):
  - pol_osr_cov: Octave mode: all 30 calls identical (default mode: 44 calls, 2e-13).
  - pol_osr_corr: Octave mode: calls 1-338 identical; call 339 differs in x: csminwel's cliff branch
    `Hcliff = H + diag(diag(H).*rand(nx,1))` draws from the random stream; with Octave's generator (`dynare(...; random=:octave)`,
    src/matlab/rng.jl) all 458 calls identical, end point identical.
  - pol_osr_ns (tolerance 0.02 in the test; JDyn was 0.97% off): Octave mode: first different f at call 3 (same x, 1 ulp). Stage
    dump: vx1 identical, weights identical (checked against Octave's M_.osr.variable_weights); cause: the loss
    `weights(:)'*vx(:)` (sparse weights: Octave adds the 20 nonzero products sequentially in column-major order) was Julia's `sum`,
    which reassociates (SIMD) from 16 terms on. Fix (both modes, free): sequential sum (`_ssum`). After, with Octave's draws: all
    3408 calls identical, 164 iterations, end point identical (was 0.97% off).
  - pol_osr_planner: already identical (20 iterations, 76 calls) in both modes.
- Test (test/test_optimal_policy.jl): the `@test_broken` branch is gone; pol_osr, pol_osr_corr, pol_osr_cov and pol_osr_ns now run in
  Octave mode with Octave's draws and assert Dynare's iterations, funcCount, optimum x and objective with `==`; the default-mode
  tolerance checks stay for corr/cov/ns (unchanged tolerances), pol_osr's default-mode check is replaced by the exact one.

## Item 2: DSGE-VAR mode (est_dvar -DVARIANT=1, csminwel) -- DONE in Octave mode
Harness: /tmp/fid2/dyn/matlab/estimation/dsge_var_likelihood.m wraps the original (dsge_var_likelihood_orig.m) and appends every
call's x, fval, info(1), info(4) (hex) to $DL_TRACE; the original saves every stage (moments, T, R, Q, R*Q*R', the Lyapunov solution,
the autocovariances, GXX, GYX, inv(GXX), PHI_star, SIGMA_u_star, tmp2, SIGMA_u_tilde, PHI_tilde, prodlng1/2, lik, lnprior) at the calls
in $DV_DUMP. JDyn: `_OBJ_TRACE[]`; /tmp/fid2/dvar/path.jl, stage.jl.
- Octave: 710 calls, mode = the reference store's xmode (0.0). JDyn in Octave mode before: first call differs (f 300.2110898503796 vs
  300.21108985032527, 1.8e-13 relative); stage dump at call 1: T, R, Q, lnprior identical; the data moments mYY/mYX/mXX already
  differ (up to 1.7e-13), and every stage after them. Causes (dsge_var_likelihood.m was not covered by Octave mode):
  var_sample_moments.m's Y'*Y and X'*X are dsyrk in Octave (xgemm with the same operand), Y'*X dgemm (JDyn: OpenBLAS); R*Q*R',
  T*tmp0, iGXX*GYX', GYX*PHI_star, tmp1*tmp2*tmp1', tmp2*tmp1' are xgemm (JDyn: OpenBLAS); inv(GXX), inv(lam*T*GXX+mXX) and
  det(...) are Octave's inv/det by matrix type (Cholesky for an exactly symmetric matrix, else LU; JDyn: Julia's inv/det);
  gammaln is glibc's lgamma (JDyn: SpecialFunctions.loggamma); log is glibc's.
- Fix (src/dsge_var.jl, src/octave_arith.jl `_glgamma`): in Octave mode the moments and every product/inv/det above are Octave's
  (omtimes, oinv, octave_inv_det_rcond); in both modes (free): glibc lgamma and log, sequential sums, the scalar factors grouped as
  the .m file writes them. Moments cached per mode.
- After (Octave mode): all stages at call 1 identical; all 708 distinct calls identical in x and f (JDyn evaluates x0 three times
  in a row, Octave twice: a repeated evaluation of the same point, no effect); mode and log density = Dynare's to the last bit.
  Default mode: first divergence still at call 1 (the operations above), mode now 4.6e-5 from Dynare's (was 1.13e-4).
- Test (test/test_dsge_var.jl): broken branch removed; default-mode check `< 1e-4` (unchanged tolerance, passes) plus an Octave-mode
  run asserting the mode and log density with `==`.
- Seen on the way (not in the item list): est_endo -DVARIANT=20 (endogenous prior, csminwel) is 1.2e-5 (default) / 1.4e-5 (Octave
  mode) from Dynare's mode, within its test tolerance 1e-4; endogenous_prior.m is not covered by Octave mode (open).

## Item 3: OccBin regime ties -- process-order dependence: not reproducible (evidence below); ties: traced, OPEN (needs Octave-mode PKF)
### The reported process-order dependence
Script /tmp/fid2/occ/ties.jl: the regime differences from Dynare of the PKF at the three rbc vectors and of the smoother
(regime_history, realtime_regime_history) at x0.
- Fresh process, first thing: pkf1 [], pkf2 [50, 53], pkf3 [], smoother [], real-time [].
- Same process after test_occbin_estimation.jl, test_occbin.jl, test_occbin_options.jl, test_optimizers_exact.jl (each run in full,
  in that order; the 3 Dec suite ran test_optimizers_exact.jl then test_occbin_estimation.jl in one child): identical after each.
- Long-lived dev runner (OSR, DSGE-VAR, Octave mode switched on and off many times) and with Octave mode on: identical.
- Suite logs: /tmp/main-ports1-suite.log (2 Dec 20:08, before fidelity1): the smoother test asserted `diff == [50]` and passed;
  /tmp/main-all-suite.log (2 Dec 20:52, fidelity1 merged): the PKF testset failed (pkf1 [] vs expected [50], pkf2 [50, 53] vs
  [53, 54]) and aborted the file, so the smoother testset did not run there; /tmp/bugwarn-suite.log (3 Dec 17:14, full suite):
  smoother testset "20 pass, 2 broken", i.e. [] for both histories, as alone. So the "[50] in the full suite" observation compares
  a suite run before fidelity1 (where [50] was the result) with a dev run after it ([]): a change across commits (fidelity1's
  arithmetic), not a state leaking within a process. No leaking state found; globals reviewed: the rule-memo trie (per Occbin
  object, results independent of the memo by construction), `_CONDITION_CACHE`, `_STREAMS`, `_SINGULAR_F` (reset per call),
  `_OCT_STRUCT` (Octave mode only), `_QZ_CRIT` (set before each use); no test changes BLAS threads or FP state.
### The ties themselves
Harness: /tmp/fid2/dyn/matlab/+occbin/kalman_update_engine.m appends, at every period where both candidate updates exist, t, likx,
likx1 (hex), info1, isequal(regx1, regx) and likx1 < likx to $PKF_TRACE (/tmp/fid2/occ/oct: rbc model, the three vectors). JDyn: hook
`JDyn._PKF_TRACE[]` (src/occbin_filter.jl, `_engine`), /tmp/fid2/occ/pkfcmp.jl.
- Octave, vector 2: t = 50: likx c011426af8abb8bf, likx1 c011426af8abb8be (1 ulp apart); t = 51: 1 ulp; t = 53: equal; t = 54: 1 ulp.
  Vector 1, t = 50: 1 ulp. The regime reported is decided by these last bits.
- JDyn, vector 2, t = 50: the same two values, (-4.314861188393648, -4.314861188393649), but attached the other way round to the two
  candidates; Octave (-4.314861188393649, -4.314861188393648).
- First divergence: the filter's per-period likelihood already differs at period 1 (vector 1) / 3 (vector 2) in Octave mode
  (default mode: period 1); 26-32 of 169 periods differ in Octave mode, 105-110 in default mode; of the 89 candidate pairs 51-58 are
  bit-identical. Octave mode does not cover the OccBin code (occbin.solver's time-varying rules, kalman_update_algo_1.m's products,
  inv/log det of F, the base filter in occbin mode). Settling the ties needs those in Octave mode; not done in this round (items 4,
  5 first). Status: OPEN; the test's OPEN_TIES/broken branches are unchanged.

## Item 4: filter_step_ahead/trend_cycle_decomposition (partial at de7a168, wrong at a52a044) -- cause found; remaining difference open
- Which change: the fidelity1 merge (a52a044), through the posterior mode, not through the smoother. Sweep rows (de7a vs a52a,
  /home/claude/accept_main_{de7a,a52a}/_verdicts.json): at de7a the csminwel mode was 3.8e-6 relative from Dynare's, so every
  MCMC-dependent row was "skipped" (posterior means, deciles, HPD, densities of the smoothed/updated/filtered variables) and the file
  was partial; at a52a fidelity1's csminwel arithmetic (Octave's norm, reference dgemv/ddot, glibc pow) puts the mode on Dynare's
  (posterior.optimization.mode: match), the MCMC is replayed with Octave's generator and those rows are compared: Mean, Median,
  Var, deciles, HPD of every smoothed/updated/filtered series match, and so do UpdatedVariables.density and
  FilteredVariables.density; SmoothedVariables.density and SmoothedShocks.density differ (det class, rtol 1e-8).
- Why: the density rows are kernel density estimates (512 points) of the smoothed series over the draws. The smoothed draws differ
  from Dynare's by 6e-11 (SmoothedVariables.Mean.yp, a52a) to 2.2e-10 (Octave mode, this branch); the x grid by 4e-11; the
  density values f (up to 1423) by 1.8e-5, i.e. 1e-9..1.2e-8 relative: the spread of the draws is 7.5e-3, so the density amplifies
  a 1e-11 difference of the draws by about 1/spread. (/tmp/fid2/tcd_cmp.py.)
- The first divergence of the smoothed draws themselves is in the diffuse smoother's arithmetic (the model has a double unit root:
  yp and mu); item 5's ordering fix does not change this file's result. Octave mode does not cover the smoother
  (missing_DiffuseKalmanSmootherH1_Z.m's products); OPEN: needs an Octave-mode smoother and a per-draw trace.

## Item 5: diffuse-smoother class (Jacob's go-ahead 3 Dec) -- DONE
- Fix (src/smoother.jl `_pinf_pstar_dr`): compute_Pinf_Pstar is called on the system in decision-rule order, as DsgeSmoother.m
  does (T, R permuted by order_var; the expanded measurement-error system with its error states after the variables; mf in varobs
  order, or find(any(Z)) order for the system expanded before the call), and the result is mapped back to declaration order.
  Not covered: Dynare restricts the smoother's system to union(observed + states, var_list) when the var_list after the command
  is a strict subset; JDyn uses all variables (no test file of the class has such a list: all list every variable or none).
- Acceptance (Octave mode + Octave draws + bugs reproduced, as the sweep; c30b sweep verdicts recomputed in /tmp/fid2_c30b):
  kalman_filter_smoother/fs2000_smoother_only_ns wrong -> match; kalman_initial_state/fs2000_ns_smoother_only_initial_state
  wrong -> match; kalman_filter_smoother/test_compute_Pinf_Pstar (+ _data) wrong -> match; kalman_filter_smoother/fs2000a
  wrong -> partial (Init_State now within the allowance; what remains is the chain's mode, 3.5e-7 relative);
  fs2000_smoother_only, kalman_initial_state/fs2000_smoother_only_initial_state, SOE: match (unchanged).

## Item 7a (sweep, Octave mode only) -- fixed, acceptance pending
- example2long(_use_dll): the preprocessor's MATLAB output splits long expressions into temporaries (`paren32_tmp_var_k = ...;`),
  which the Octave-mode translation dropped (UndefVarError). Now translated as locals.
- no_deriv_given(_dll): `TEF_0 = extFunNoDerivs(...)` (external function) cannot be translated; the translation dropped the line
  (UndefVarError `TEF_0`). Now any assignment the translation does not know makes it give up, and the model keeps the functions of
  the preprocessor's Julia output (as for other untranslatable files).
- bkk_1992: dgges info=38 (n+2: reordering failed, rounding made the selection ambiguous) on the reference LAPACK. Traced: given
  Octave's E and D, JDyn's mjdgges port returns Octave's ss, w, sdim exactly (info 0). The inputs differ: the steady state
  (steady(tolf=1e-6), numerically solved) differs from Octave's by up to 2e-9 in 40 entries, so the Jacobian differs (52 entries,
  2.9e-10) and the reordering fails on JDyn's matrices. First divergence: the steady-state solver's path (not covered by Octave
  mode; OPEN). Change: in Octave mode a dgges reordering failure (info > n) falls back to the default solver (which falls back
  to schur + ordschur), with a warning; any other dgges failure is still an error (Dynare's info 2).

## Item 7a acceptance (Octave mode + Octave draws + bugs reproduced)
- stochastic_simulations/example2long: port-error -> match. examples/macroprocessor/bkk_1992: port-error -> match (with the
  default-solver fallback after the reference dgges's reordering failure; the steady state still differs from Octave's within
  tolf=1e-6, first divergence named above). external_function/no_deriv_given: port-error -> wrong with the same numbers as in
  default mode at de7a/a52a (dr.ghxx 1.2e-3 etc.: second derivatives of an external function without derivatives, Dynare's
  finite differences; pre-existing, not an Octave-mode issue).

## Item 7b (sweep: partial -> wrong in Octave mode) -- per file
Common cause of the verdict change: in Octave mode the posterior mode is now Dynare's (posterior.optimization.mode: match), so the
comparator compares the MCMC-dependent fields it used to skip ("evaluated at a different optimiser end point").
- smoother2histval/fs2000_smooth_stoch_simul (mh_replic=2, one block: one kept draw).
  (a) posterior.metropolis.mean: Dynare's is a scalar: GetPosteriorMeanVariance.m starts from the scalar mean 0 and the first kept
      file is a single draw, so `sum(x2)'` is the sum over the parameters (registered bug mh-posterior-mean-variance; its
      replication filled a vector with that scalar). Fixed: under replicate_dynare_bugs the scalar is stored; corrected by default.
      Bug text and README updated.
  (b) posterior_variance / std and the Var of smoothed series: Octave's var of a single value is 0 (NaN for NaN/Inf; checked in
      Octave 8.4: var(5) = 0, var(NaN) = NaN); JDyn divided by n-1 = 0 (NaN). Porting error, fixed (`var_`).
- estimation/fs2000_calibrated_covariance: variance_decomposition_ME (stoch_simul periods=1000, simulated moments, disp_moments.m):
  Dynare draws the measurement errors as randn(n_ME, periods)'*chol(M_.H(i_ME,i_ME)); JDyn multiplied by sqrt(diag(H)) (a
  diagonal H assumed), wrong with the calibrated ME covariance of this file. Porting error, fixed (chol of the full M_.H, passed
  from the workspace; Octave's chol and xgemm in Octave mode).
- kalman_filter_smoother/compare_results_simulation/fs2000_loglinear: dr.ghx/ghu after the file's own
  `[oo_.dr,info,M_.params] = resol(0,M_,options_,...)` were the level rules: JDyn's resol (the MATLAB builtin of the .mod-file
  interpreter and the driver's) ignored options_.loglinear. resol.m converts ghx/ghu (stochastic_solvers.m) and keeps dr.ys in
  levels. Porting error, fixed in both resol implementations.
- prior_posterior_function/fs2000_prior_posterior_function: prior_function_results differ from the first draw (alp 0.3643 vs
  0.3459). Proven not reproducible by Dynare itself: prior_draw uses betarnd/gamrnd, i.e. Octave's randg, whose state
  set_dynare_seed does not set under Octave (it seeds rand and randn only, set_dynare_seed.m lines 105-128) and which Octave seeds
  from entropy at start-up: two Octave runs with rand('state',0); randn('state',0) give randg(2) = 0.5776 and 1.6178. The field
  is random in Dynare's own reruns; decision for the comparator (Jacob): class it as non-replayable (accept_known.json).
- estimation/TaRB/fs2000_tarb: mode and Variance match, the TaRB chain does not (posterior means 1e-2 apart): the tailored
  random-block sampler is not replayed draw for draw. OPEN (needs a per-draw trace of the TaRB sampler: block permutation,
  per-block csminwel, proposal).

## Acceptance after the 7a/7b fixes (Octave mode + Octave draws + bugs reproduced, JDYN_PRECOMPILE_WORKLOAD=none workers)
- kalman_filter_smoother/compare_results_simulation/fs2000_loglinear: wrong -> match.
- smoother2histval/fs2000_smooth_stoch_simul: wrong -> match.
- estimation/fs2000_calibrated_covariance: wrong -> partial; variance_decomposition_ME now matches; left:
  posterior.optimization.Variance, Dynare stores a 3x3 NaN matrix (its Hessian is singular, rcond 3.2e-21 in Dynare's log), JDyn
  an empty matrix (not traced).
- kalman_filter_smoother/algo4: still wrong: it reads algo3's mode file and algo3's csminwel mode is 5.4e-5 relative from Dynare's
  (algo3: partial, optimiser end point): item-6 class, not item 5.

## Summary (end of this round)
| item | status | evidence |
|---|---|---|
| 1 pol_osr | DONE in Octave mode; test exact (broken branch removed) | 225/225 objective calls identical; also pol_osr_corr (458, with Octave draws), pol_osr_cov (30), pol_osr_ns (3408, was 0.97% off: Julia's SIMD sum) |
| 2 DSGE-VAR mode | DONE in Octave mode; test exact plus default-mode check (broken branch removed) | 708/708 distinct calls identical, mode and log density bit-identical |
| 3 OccBin ties | process-order dependence not reproducible (cross-commit observation); ties traced, OPEN | candidate likelihoods 1 ulp apart; PKF not covered by Octave mode (per-period lik differs from period 1-3) |
| 4 trend_cycle_decomposition | cause found (fidelity1's exact mode exposes the MCMC density rows); remaining OPEN | density amplifies 1e-11 differences of the smoothed draws (smoother not in Octave mode) |
| 5 diffuse smoother order | DONE | fs2000_smoother_only_ns, fs2000_ns_smoother_only_initial_state, test_compute_Pinf_Pstar: wrong -> match; fs2000a wrong -> partial |
| 7a port errors | DONE (no_deriv_given back to its default-mode verdict) | example2long, bkk_1992: match |
| 7b partial -> wrong | fs2000_loglinear, fs2000_smooth_stoch_simul: match; fs2000_calibrated_covariance: partial; prior_posterior_function: proven not reproducible by Dynare (randg unseeded); fs2000_tarb: OPEN | see above |
| 6 MH_recover / optimiser end points | not started | |

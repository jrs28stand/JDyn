# fidelity3 progress log (branch fidelity3 from main b29eb13)

Standard (Jacob): no difference is accepted as noise without the first divergence found by a call-by-call trace from identical inputs,
then either a fix or a replay proof naming the diverging operation; no tolerance relaxed.
Scratch: /tmp/fid3 (Octave: a copy of Dynare 7.2's matlab tree in /tmp/fid3/dyn/matlab with traced routines, the rest symlinked;
/tmp/fid3/octrun.sh <dir> <mod> runs a file there with `PF_TRACE` set; /tmp/fid3/cmptrace.py compares two traces line by line;
Octave 8.4's sources of the sparse solvers in /tmp/fid3/octsrc, fetched from the gnu-octave GitHub mirror, tag release-8-4-0).
Acceptance (single files): /tmp/fid3/acc.sh <ids> (Octave mode, Octave draws `JDYN_ACCEPT_RNG=octave`, bugs reproduced, as the sweep).

New debugging hook: `JDynCore._PF_TRACE[]` (src/steady.jl) receives one line of text at the points where the traced Octave copy writes
its trace: `DS in/start/out` (dynare_solve), `TRcall`/`TR` (trust_region.m iterations), `SS1`/`SS2` (terminal steady states of
create_scenario), `HOM` (homotopy iterations), `N`/`L` (sim1's Newton iterations and linear solves), `INFO` (pfwee periods). Values
are hex, as Octave's num2hex.

## Item 1: pfwee_homotopy_marginal_linearization, pfwee_homotopy_marglin_condpaths (and the condpaths class) -- DONE
First divergences, in the order the trace found them (each fixed, then the trace rerun):
1. The initial `steady`: dynare_solve randomises the zero initial guess (rand*10) and trust_region.m stops at tolf; the result was
   identical to Octave's (`DS out` 400029f800028e97,...), but JDyn then *polished* the root to machine precision (a JDyn addition,
   5e-8 relative here). Fix (both modes, logic): under `dynare()` (the driver marks its model, `m.cache[:dynare_driver]`) every
   numerically solved steady state is Dynare's dynare_solve as it is, with options_.solve_algo (4 included): no polishing, no
   fallback search (`_dynare_asis`, `_solve_static(...; asis)`). pydyn does the same (`model._dynare_solve_algo`). The Model API
   (`steady_state(m)` outside dynare()) keeps the polished root.
2. JDyn solved the file's `steady` statement three times: the driver, then each replay of the declarations (`_pf_replay`, called by
   the pfwee setup and solver), each drawing new random initial guesses from the run's stream. Fix: the driver records what each
   `steady` statement computed (parameters, exogenous values in, steady state and parameters out); a replay at the same parameters and
   exogenous values takes that result (Dynare runs the statement once).
3. The terminal steady states of the homotopy (create_scenario): Dynare sets options_.solve_algo = simul.steady_solve_algo (13 here)
   with steady_tolf/steady_tolx/steady_maxit; JDyn used its own default solver (and treated a result far from the guess as a failure:
   a JDyn heuristic). Fix: `steady_solve_algo`, `steady_tolx`, `steady_maxit` are honoured (were "JDyn has one steady-state solver"),
   evaluate_steady_state semantics (the solver's errorflag decides), heuristic removed.
4. solve_algo 13 (block_trust_region MEX, trust_region.f08) in Octave mode: gfortran's NORM2 (running scale from 1), the reference
   dgemv (with beta = 1 for `w = fvec + fjac*p`, as matvecmul_add), dgesv = dgetrf + dgetrs, dgelsd (src/steady_algos.jl); the final
   `maxval(abs(fvec)) > tolf` check skips NaN as gfortran's MAXVAL (JDyn treated any NaN as failure). trust_region.m / dogleg (solve_algo
   4, 9) in Octave mode: liboctave's vector norm, glibc pow for `^2`, reference dgemv, column sums of squares in order.
5. sim1's Newton step `A\b` (600 x 600, nnz 1996): Julia's UMFPACK differs from Octave's in the last bits (1.5e-13 at the first solve).
   New src/octave_sparse.jl: Octave 8.4's sparse backslash (dSparse.cc / MatrixType.cc read): the matrix-type probe (diagonal,
   (permuted) triangular, tridiagonal, banded, hermitian, full; bandden 0.5 with 8.4's formula), the substitution loops, dgtsv/dptsv,
   dgbtrf/dgbtrs (dpbtrf/dpbtrs), the system libumfpack with Octave's Control (defaults, piv_tol 0.1, FIXQ 1, IRSTEP 1 for the solve,
   singular when rcond + 1 == 1), and Octave's singular fallback dmsolve (CXSparse cs_dl_dmperm, square part by UMFPACK again, then
   SuiteSparseQR_min2norm<double,long> as sparse_qr::solve calls it). Libraries opened with dlmopen in their own namespace (their BLAS
   is the reference one). Checked against Octave on 60 random systems (general, banded, tridiagonal, PF-like block tridiagonal,
   triangular, singular): all 60 solutions bit-identical (/tmp/fid3/sp). Not ported: CHOLMOD for a full symmetric positive-diagonal
   sparse matrix (UMFPACK is used; no PF Jacobian has that structure).
   lin_solve.m semantics (both modes, logic): x = 0 when norm(b) < sqrt(eps); non-finite entries set to 0 unless
   allow_nonfinite_values (JDyn returned NaN and kept iterating on NaN).
6. create_scenario's `exoorig*share/shareorig + exobase*(1-share/shareorig)`: JDyn computed exoorig*(share/shareorig) (1 ulp in the
   terminal exogenous value at information period 5, hence a different steady state). Fix: left to right as the .m file.
7. The marginal-linearization extrapolation `endo + (endo - extra)*(1-share)/fallback`: left to right (JDyn grouped (1-share)/fallback).
After: the traces are identical line for line (621 Newton/homotopy lines of pfwee_homotopy_marginal_linearization); oo_.endo_simul,
exo_simul and steady_state bit-identical to the reference store for pfwee_homotopy_marginal_linearization, pfwee_homotopy_marglin_condpaths,
pfwee_homotopy_linearization, pfwee_homotopy_linearization_condpaths, homotopy_linearization_condpaths, homotopy_marglinearization_condpaths,
homotopy_marginal_linearization, homotopy. Acceptance (single files): all six wrong files of the class -> match (pydyn's accept_known
lists homotopy_linearization_condpaths & co. as "Octave's sparse LU last bits (accepted)": that class is now reproduced, the
accept_known entries can go).

## Item 2: bkk_1992 / model_info/bkk -- DONE
- With item 1's changes the steady state of `steady(tolf=1e-6)` was 3.6e-15 from Octave's (22 of 42 entries; before 2e-9). Trace of
  trust_region.m (TR lines): first difference at the first iteration of the 36-variable block, the dogleg's Gauss-Newton step:
  Octave's fjac is a *sparse* matrix (the static_g1 file returns one), so `r \ b` is the sparse backslash (UMFPACK); JDyn used the
  dense LAPACK solve. Fix (Octave mode): `_dogleg_octave(...; sparsejac)` uses `osparse_mldivide` when the Jacobian is the model's
  (dynare_solve with an analytic Jacobian); the block test norm is liboctave's.
- After: every trust_region iteration identical; oo_.steady_state and dr.ghx bit-identical for bkk_1992 and model_info/bkk.
  Acceptance: both match.

## Item 4: prior quantiles -- DONE (port); slice files: OPEN
- New src/octave_specfun.jl: the statistics package 1.6.3's betainv (Newton on betacdf/betapdf), gaminv, norminv, wblinv and
  Octave 8.4's gammaincinv.m, gammainc.m, betainc.m, __gammainc__/__betainc__ (continued fractions) and erfcinv (lo-specfun.cc),
  scalar, with glibc's pow/exp/log/log1p/expm1/erf/tgamma/lgamma and Octave's scalar `^` (pow). Checked against Octave on 672
  (p, a, b) cases for each of betainv, gaminv, norminv, wblinv, gammaincinv, betainc, gammainc: all bit-identical (/tmp/fid3/q).
  prior_bounds (truncated bounds: prior_trunc, the slice sampler's 1e-10, prior plots) uses them; JDyn's own inverse-CDF prior draws
  on Julia's stream keep SpecialFunctions.
- estimation/slice/fs2000_slice_use_prior: traced with a traced Octave run that records its randg draws (pydyn's
  tools/replay_octave) replayed into JDyn: first divergence at call 2, the slice sampler's prior draw (use_prior_draws): JDyn drew
  gamma/beta priors by inverse CDF of one uniform each; prior_draw.m uses gamrnd/betarnd (randg). Fix: on Octave's MCMC stream the
  chains' prior draws are `prior_draw_dynare` (src/prior_command.jl, prior_draw.m's order, randg replayable). After: all 7516
  objective calls identical. Second fix: after an MCMC run without a mode search JDyn ran no smoother (dr.* and the smoothed
  variables were "not produced"); dynare_estimation_1.m runs the frequentist smoother at the posterior mean unless the Bayesian
  smoother ran. Against the reference store (its replay recording): every compared field equal except posterior densities
  (<= 8e-14, kernel density arithmetic) and MHM 2e-13.

## Item 5: estimation set-up -- (a), (b), (c) DONE; (d) not applicable
- (a) dynare_estimation_init.m (line 512): the steady state at the initial values (from oo_.steady_state) becomes oo_.steady_state
  and the guess of every likelihood evaluation's numerical steady state (JDyn started each from the .mod file's initval).
  estimation/no_init_estimation_check_first_obs/fs2000_init_check: partial -> match (acceptance).
- (b) Octave mode: dsge_conditional_likelihood_1.m (chol(inv(Q)), [L,U] = lu(R(Z,:)) with L = P'*L, U\(L\Y) by Octave's dense
  solve, sequential prod/sum, glibc log, reference dgemv/ddot). estimation/conditional-likelihood/1/fs2000_estimation_conditional:
  every compared row matches (left: convergence.raftery_lewis not produced, not in my items).
- (c) DSGE-VAR: the smoother after the estimation runs on the sample extended by dsge_varlag (makedataset with dsge_var*dsge_varlag
  initial conditions): Smoother rows now 94 periods as Dynare's (values within 5e-14: the smoother's arithmetic, below). Mode
  identical; posterior means 1e-15 relative off (draws not traced). The acceptance runner does not run the entry's data generator
  (simul_hybrid.mod) with --ids/--only here (refused: data file missing) -- checked in the dev runner instead.
- (d) discretionary_policy/dennis_1_estim is refused by JDyn at 15a7: nothing to compare.
- Also: posterior_moments' mean/var are Octave's mean.m/var.m (sequential sums; Julia's `sum` is pairwise).

## Diffuse filters and estimation paths (item 3's filter part, item 6)
- Octave mode: compute_Pinf_Pstar.m statement for statement (schur/ordeig/ordschur, products in the m-file's order, Octave's inv
  and `\`, liboctave vector norm); kalman_filter_d.m (rank by dgesvd, Octave's rcond/det/inv, reference products);
  univariate_kalman_filter_d.m (Pstar's update associated as the m-file, outer products as single multiplications); after the diffuse
  stage kalman_filter.m runs with Zflag = 1, so (K*Z)*P sums over the states in their order (`zflag` keyword).
- Octave's inv of a matrix with NaN is all NaN, with Inf all Inf (checked in Octave 8.4); dynare_estimation_1.m inverts a non-finite
  Hessian that way (std Inf), JDyn stored NaN.
- disp_moments.m in Octave's operations (sequential means, `y.^3` = y.*y.*y and `y.^4` = pow as Octave's elem_xpow, dsyrk).
- Prefilter: nanmean.m (dseries' version, Octave's mean: a sequential sum); JDyn used Julia's pairwise sum.
- Recursive estimation: a 1x1 options_.first_obs was read as "not set" and reset to NaN after the first estimation, so the later
  estimations started at observation 1; initial_estimation_checks evaluates at the mode-file values as Dynare.
- Results (call-by-call against traced Octave, `dsge_likelihood.m` wrapper /tmp/fid3/dyn): kalman/likelihood_from_dynare/fs2000ns_uncorr_ME
  all 373 optimiser calls identical (was 2), oo_ identical except smoother rows <= 1e-14 relative; recursive/ls2003 all 8766 calls
  identical (was 11), oo_ identical except smoother rows <= 6e-15.
- Not done: the smoothers (missing_DiffuseKalmanSmootherH1_Z.m / H3_Z.m) in Octave mode: the remaining 1e-15..1e-14 differences of
  SmoothedVariables & co. (within the det tolerance); the OccBin piecewise filter in Octave mode (OPEN_TIES unchanged).

## Item 6: optimiser end points / TaRB -- fs2000_tarb DONE in Octave mode
- estimation/TaRB/fs2000_tarb: first divergence (after the 454 calls of the mode search and Hessian, all identical) at the chains'
  starting points: Dynare's `d*mh_init_scale_factor*mh_jscale` is (d*f)*j, JDyn d*(f*j); `randn(1,n)*chol` is dgemv('T') (JDyn:
  OpenBLAS). Then (call 2386) the TaRB block proposal: Octave's inv of the block Hessian and chol (dpotrf 'U'), and
  multivariate_normal_pdf in Octave's operations (pow for the scalar powers, triangular solves, scaled row times column, glibc exp
  and log). After: all 17603 objective calls identical (was 454); oo_ equal except posterior densities (<= 3e-15) and MHM (2e-12).
  MH_recover/fs2000_recover_tarb uses the same sampler (not rerun here).
- recursive/ls2003 (dr.ghx 0.96 off): prefilter mean (nanmean = Octave's sequential mean); the second recursive estimation started
  at observation 1 (a 1x1 options_.first_obs read as "not set" and reset); initial checks at the mode-file values. After: all 8766
  calls identical. ls2003_bayesian* use the same path (not rerun).
- kalman/likelihood_from_dynare/fs2000ns_uncorr_ME: see the diffuse filters above (373/373 calls).
- observation_trends calib_smoother (6 files): FilteredVariablesShockDecomposition 0.4 off: the filter decomposition skipped period 1
  (JDyn looped from max(d,1)+1, Dynare from max(d,1)); now equal to 1e-15. ML/Trend_prefilter_first_obs: all 88 calls identical,
  posterior_std_at_mode equal.
- Not traced: estimation/system_prior_restriction/Gali_2015 and examples/estimation/gali_2015 (prior_function draws with unseeded randg
  before the estimation), MH_recover files other than by the TaRB fix.

## Open / for the sweep
- The driver change (no polishing of numerically solved steady states under dynare()) moves every such steady state to Dynare's
  tolf-stopped point (both modes); expected to fix more files than it breaks (it is Dynare's value), but only the sweep can tell.
- Not in my item list but seen: deterministic_simulations/Solow_no_varexo and simul_ZLB_purely_forward (and the solve_algo_12_14
  folder): sim1_purely_backward/forward.m solve each period with dynare_solve at dynatol.f; JDyn's `_pf_sim1_recursive` runs Newton
  to convergence (1e-5 differences). rbc_det5: bytecode block Newton (pydyn: unresolved).

## Checks (dev runner, before the full suite)
- test_perfect_foresight (one assertion changed: with Dynare's terminal steady state, left at its solver's tolerance, the default run
  already meets tolf=1e-13, so "tight needs exactly one more Newton iteration" became ">="), test_parity_homotopy, test_parity_steady,
  test_dsge_var, test_samplers, test_fidelity1, test_fidelity2, test_smoother, test_moments, test_optimizers_exact, test_results,
  test_results_estimation: all pass. Precompilation (JDYN_PRECOMPILE_WORKLOAD=none): clean.
- Acceptance (single files, Octave mode + Octave draws + bugs reproduced): the six homotopy condpaths/marginal files, bkk_1992,
  model_info/bkk, fs2000_init_check: match; fs2000_estimation_conditional: only a not-produced raftery_lewis row; nine
  previously-matching files spot-checked after the steady-state change: still match. The full suite and sweep are for the main
  session.

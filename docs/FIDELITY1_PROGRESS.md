# fidelity1 progress log (branch fidelity1 from main de7a168)

Standard (Jacob, 2 Dec): every difference from Dynare 7.2 / Octave 8.4 is traced call by call to its first divergence and then
fixed, or proven (Octave's intermediate values fed into JDyn reproduce Octave bit for bit from there, and the diverging operation is
named with the reason it cannot be reproduced). Scratch: /tmp/fid (Octave copies of Dynare's matlab tree in /tmp/fid/dyn with traced
routines). Octave harness validated on fs2000_ML: 8 iterations, 1396 calls, the reference store's mode (Using /root/ref/dynare-7.2
with its build-octave; no DYNARE_BUILD_DIR needed).

## New: src/octave_arith.jl (one place for Octave's elementary arithmetic)
The scattered helpers (cmaes' glibc exp/log/pow and reference dgemv/dgemm loops, fminunc's ddot/dgemv('T')/norm_accumulator_2) moved
into one file; optimisers' own bookkeeping uses them unconditionally (small vectors: no measurable cost).
Debugging hook `JDyn._OBJ_TRACE[]` (estimation.jl): called after every `_dsge_likelihood` evaluation; nothing by default.

## Item 1: csminwel Cliff test tolerance -- DONE
- Trace (Octave: csminit1.m/bfgsi1.m shadowed, every csminit's g, H0, dx, dxnorm, dfhat, gnorm and every BFGS update recorded;
  /tmp/fid/cliff): JDyn's inputs fed with Octave's values:
  - first divergence: csminit call 1, `gnorm = norm(g)`: Julia's `norm` (BLAS dnrm2-style) != Octave's norm_accumulator_2 (differs
    in 17 of 34 csminit calls); `dxnorm` likewise (14 of 34); `dx = -H0*g`: OpenBLAS dgemv != reference dgemv in 24 of 34 (from
    call 2); bfgsi1: H differs from update 4 of 15. With Octave's norm and reference-order dgemv/ddot all 34 csminit and 15 BFGS
    updates are bit-identical to Octave's.
  - also: `factor^0.6`, `factor^6` and `norm(x2-x1)^2` are pow() in Octave (glibc); Julia's `^` is its own (now _gpow).
  - the test objective tobj.m: Octave's scalar `x^2` is std::pow, which differs from x*x in about 1 in 1000 cases (1e5 random
    arguments: 92 differ). The Julia test objective now uses pow (with it, the objective equals Octave's at all 439 points; with
    x*x at 438).
- Fix: src/estimation.jl `_csminit`, `_bfgsi`, `csminwel` (also used by newrat/mr_gstep).
- Before: first 31 calls identical, final fh 3.35e-8 from Octave's (test tolerance 1e-7).
  After: all 439 calls, itct 22, fcount 439, retcode 6 identical, fh and xh bit-identical (0.0). Test restored to 1e-12 and
  asserts bit identity of every call and of the end point.

## Item 2: fs2000_ML newrat end point -- IN PROGRESS
Harness: /tmp/fid/ml (fs2000_ML.mod cut after the estimation command; Octave run with a traced penalty_objective_function.m that
writes every call's x, f, info and, for mr_hessian's calls, the likelihood contributions; traced mr_hessian.m/csminit1.m dump their
internals per call; dsge_likelihood.m/dyn_first_order_solver.m dump every stage of the first likelihood call). Octave: 8 iterations,
1396 calls, mode = the reference store's (rho 0.72994, psi 0.99999909, log lik 1203.837).
- Natural run before: first different x at call 10 (mr_hessian's step from objective values 2.7e-12 apart at x0); JDyn ends at
  1193.93 (rho -0.40).
- Replay (JDyn's newrat fed Octave's recorded f and contributions, keyed by x bits), before: first different x at call 27, the
  first csminit step after mr_hessian. Causes found (porting errors, fixed):
  1. `ihh = A'*(hh_mat\A)`: Julia's `\` on the dense symmetric hh_mat is an LU solve; Octave's Matrix::solve probes the matrix type
     and uses Cholesky (dpotrf 'L'/dpotrs) for a symmetric matrix with positive diagonal. Now `omldivide` (src/reflapack.jl).
  2. `gga'*gga`, `ggh'*ggh`: Octave computes X'*X of one variable with dsyrk (sequential sums); OpenBLAS's gemm differs. Now `omtimes`.
  3. `A = diag(2 h1)` is a diagonal matrix in Octave: `A'*X` scales rows exactly (was a gemm with zeros).
  4. `norm(gg)`, `norm(x - xparam1)`: Octave's norm_accumulator_2; `inv(hhx(...))`: Octave's inv (src/octave_la.jl); csminit as item 1.
  After: replay bit-identical for all 1396 calls; end point = Octave's to the last bit (rho 0.7299350623548414, fval
  -1203.837021899198), 8 iterations, fcount 1396, exitflag 1.
- src/reflapack.jl (new): reference BLAS/LAPACK through ccall; liblapack is opened with dlmopen in its own namespace because in the
  base namespace its `libblas.so.3` dependency binds to the conda OpenBLAS that JDyn's k-order library loads under that name (shown:
  a 100x100 dpotrf gave Octave's chol bits only in the new namespace). Self-test: a 17x17 dgemm must equal the sequential sum.
- Natural run after the newrat fixes: still 1193.93: the objective itself differs (x0: -966.6894188141974 vs Octave
  -966.6894188141947). Stage by stage at x0 (Octave dump vs JDyn): params, steady state: identical; dynamic Jacobian g1: 7 of 705
  entries differ by 1 ulp. Cause: JDyn evaluates the preprocessor's Julia output, whose temporary terms differ from the .m output's:
  Julia T[12] = T[1]*T[1] with T[1] = y16*y33*y32, Octave's dynamic_g1.m prints the same node as (y(16)*y(33)*y(32)*y(16)*y(33)*y(32)),
  i.e. a left-to-right product of six factors. Then T (23/36 entries), R (12/12): JDyn's QZ solver is not dyn_first_order_solver.m.
  Model functions now use glibc pow/exp/log for Float64 (Octave's scalar ^ is pow; MODEL_ARITH_DEFS in src/model.jl; the
  steady-state module likewise) -- needed but not sufficient for g1.
- Octave mode built (off by default; `JDYN_OCTAVE_EXACT=1` or `JDyn.set_octave_exact!(true)`), src/octave_mode.jl:
  `solve_linear_re_octave` (dyn_first_order_solver.m with Octave's qr/mjdgges(dgges + Dynare's selection)/linsolve/`\`/products),
  `lyapunov_symm_octave` (lyapunov_symm.m: schur = dgeesx, ordeig.m, ordschur = dtrsen, products, solves), kalman_filter.m products
  (reference BLAS), R*Q*R'; the model's residual/Jacobian functions translated from the preprocessor's MATLAB output
  (<name>/model/octave_m, a second preprocessor run in Octave mode only). Checked on Octave's dumped inputs of fs2000_ML at x0:
  ghx, ghu, hx, gx, T, R identical (from Octave's g1); Pstar identical (from Octave's T, R, Q); LIK and the 192 per-period terms
  identical (from Octave's T, R, Pstar, Y). Also fixed in both modes: the loglinear scaling is Dynare's (1./ys).*ghx.*ys' (was ghx.*ys'./ys).
- Natural run in Octave mode: the first 756 calls are identical in x, and in f at every accepted point; the first different x is at
  call 757. Cause: the penalty of rejected points. Octave's run rejects 154 of its 1396 points (info 19: steady state that does not
  solve the static model, penalty r'*r of the complex residuals; 21: complex steady state, sum(imag(ys).^2); 6: complex Jacobian,
  sum(imag(g1).^2); 7, 22: 0.1; 3: Blanchard-Kahn); JDyn evaluates the steady state in real arithmetic and rejects every such point
  with info 22 and penalty 0.1. The penalties enter newrat's line searches and mr_hessian's step sizes.

## Item 3: fminunc (mode_compute 3) -- DONE in Octave mode
- fs2000 (test/optim/exact_fs3.mat, Octave: 349 calls, exitflag 2): Octave mode: all 350 recorded calls identical in x and f,
  exitflag 2, end point identical (0.0). Before: first 10 calls (default mode, unchanged there: likelihood bits).
- est_opt_nk (exact_nk3.mat, Octave 122 its / 1429 calls / exitflag 3): first trace in Octave mode: first different f at call 17
  (same x, 1 ulp). Stage dump at call 17 (DL_DUMP_XFILE: dsge_likelihood.m dumps when xparam1 equals a given x): g1, T, R equal; Q
  differed in 1 entry by 1 ulp. Cause (porting error, both modes): set_all_parameters.m computes Sigma_e(k,k) = xparam1(i)^2 with
  pow, then diag(sqrt(diag(Sigma_e)))*C*diag(sqrt(..)), i.e. (sd_i*C_ij)*sd_j; JDyn used x*x and C_ij*(sd_i*sd_j). Fixed in
  `_covariances`. Next first difference: call 139 (same x), the log prior: the Weibull prior's p6 3.3035248367563 vs Octave
  3.303524836756299. Cause (porting error, both modes): weibull_specification.m uses Octave's fminbnd then fzero; JDyn bisected.
  Ported fminbnd.m and fzero.m (src/priors.jl `_octave_fminbnd`, `_octave_fzero`), gamma = glibc tgamma; prior variances p2^2 as
  pow in set_prior.m. After: all 1430 calls identical in x and f, exitflag 3, end point identical (0.0). (Before: first 13 calls.)
- Complex steady states (Octave mode, src/octave_mode.jl `_octave_complex_reject`): the model's steadystate.m,
  set_auxiliary_variables.m, static and dynamic .m functions are evaluated again with `_OC` numbers (Octave's scalar semantics:
  libstdc++ std::complex of GCC 13 (/usr/include/c++/13/complex read: pow(complex,double) via clog and polar, pow(complex,int) by
  repeated squaring, double^complex), glibc clog/cexp/cpow/csqrt/cabs, libgcc __divdc3 (Smith), narrowing to real when the imaginary
  part is 0) and the point is rejected as evaluate_steady_state_file.m / evaluate_steady_state.m / stochastic_solvers.m do: info 19
  with r'*r of the (complex) static residuals, 22 for NaN residuals, 21 with sum(imag(ys).^2), else real(ys) and 6 with
  sum(sum(imag(g1).^2)) when max|imag(g1)| >= 1e-15. Dynare's codes 7 (eigenvalue 0/0), 5 (rank), 4 (indeterminacy) also mapped.
- Result, fs2000_ML in Octave mode: all 1396 calls identical in x and in f (every accepted value and every penalised value),
  8 iterations, end point = Octave's to the last bit (log likelihood 1203.837021899198, rho 0.7299350623548414, psi
  0.9999990887921287). Default mode: unchanged end point 1193.93 (rho -0.40): the first difference is the likelihood's last bits at
  x0 (2.7e-12), from the operations listed above (Jacobian temporaries of the Julia output, the QZ solver, OpenBLAS products) and the
  0.1 penalty of complex points; these are what Octave mode replaces. Decision for Jacob: whether the default should be Octave mode
  (speed below).

## Item 4
### optimizers/fs2000_5 (newrat, four estimations) -- DONE in Octave mode
Trace (tools: dsge_likelihood.m wrapped to log x, fval, info(1), info(4) of every call; JDyn's _OBJ_TRACE; two-pointer alignment that
skips repeated evaluations of one point on one side):
- first different x at call 462 with all values equal before: replay of JDyn's newrat on Octave's recorded values was exact for the
  first estimation (1100 calls), so the values had to differ: one likelihood contribution (period 85, 1 ulp) at an accepted point.
  Cause: `log(det F)` with Julia's log; Octave's is glibc's (also in the prior densities). Fixed (both modes): `_mlog` (glibc) in
  _forecast_error_inverse and lpdf_*; Weibull's `^` is pow.
- next: estimation 3 (optim Hessian 2): one f differs by 1 ulp in the final mr_hessian, which Dynare runs with the univariate filter
  (dynare_estimation_1.m); stage dump at that x (DL_DUMP_XFILE): all stages equal, Octave's lik is 192x2: the univariate filter.
  Causes: JDyn's univariate filter used OpenBLAS for T*a, T*P*T' and Julia's log; and (porting error, both modes) its contributions
  for the outer-product Hessian were the per-period sums while dsge_likelihood.m returns DLIK = [-lnprior; lik(:)] of the
  (period x observable) matrix (385 terms here, not 193). Fixed: univariate_kalman_filter returns the matrix; Octave-mode products.
- mr_gstep's robust branch (estimation 4): Octave's linspace is built symmetrically from both ends (checked against Octave on 20000
  cases); `[ones xa xa.^2/2] \ fa` is Octave's least squares (dgelsd); `min` ignores NaN. Fixed.
- Remaining by design: estimation 2 uses analytic_derivation, which JDyn honours with numerical derivatives (documented refusal-level
  approximation); Octave's and JDyn's calls part at its first step.
- After: estimations 1, 3 and 4 make Octave's calls to the last bit (1195 + 1131 + 1589 calls, every x and f); the file's reported
  optimisation (the last estimation): log density 1222.2781240081779, funcCount 1496 = Octave's (before: Octave mode 1222.2781232778
  / 1498 calls; default mode 1222.27812383 / 773 calls).
### optimizers/fs2000_9 (CMA-ES): the nondeterminism -- source found, fixed earlier (parity6); exact in Octave mode
- The rerun difference (log density 1115.5 with 11 calls vs 1210.7 with 1820) was recorded in docs/RUNTIME_PERF.md at main 8ee0d22.
  Source: at that commit `posterior_mode` defaulted to `rng=Random.default_rng()` and the estimation command did not pass the workspace
  stream (git show 8ee0d22:src/results_estimation.jl line 594: `posterior_mode(est; x0=x0m)`), so CMA-ES drew from Julia's global RNG,
  whose state depends on the process's history. parity6 (f4351a7) passes `dynare_rng(ws)`. Now reproducible: two runs in one process,
  the parity6 and main de7a sweeps: 1210.7401769732671 / 1820 calls each time.
- Octave mode: log density 1210.7401769732794 = Octave's to the last bit, 1820 calls.
### optimizers/fs2000_10 (simpsa) -- DONE in Octave mode (with replicate_dynare_bugs)
- Trace: first different x at call 21: JDyn made one more evaluation: the correction of Dynare's simpsa bug (after a multiple
  contraction Dynare recomputes the costs of only the first NDIM vertices), which JDyn applies by default (REFUSALS2 design). With
  `options_.replicate_dynare_bugs = 1`: first different x at call 685; before it call 684: Octave f = Inf (info 46: det(F) < 0 gives a
  complex log, so a complex LIK), JDyn finite. Cause (porting error, both modes): `_forecast_error_inverse` fell back to the rescaled
  branch when det(F) <= 0; kalman_filter.m only rescales when rcond(F) < kalman_tol and otherwise takes log(det(F)) (complex). Now
  NaN (rejected with the same penalty 0.1). Next: call 3076: Octave finite, JDyn NaN: univariate_kalman_filter_ss.m skips an
  observation with Fi <= kalman_tol even when Fi < 0, JDyn returned NaN there (porting error, both modes). Fixed. simpsa's
  abs(log(rand)) and the temperature formulas use glibc's log now.
- After (Octave mode, replicate_dynare_bugs): all 12976 calls identical; log density 1207.1716520887583 and funcCount 12931 =
  Octave's. Default (bug corrected): a different run by design.
### kalman_filter_smoother/algoH1 -- DONE in Octave mode given the data; the data file differs (below)
- First trace: f at call 1 differs by 1 ulp; stage dump at the first call: T, R, Q, H, Pstar identical, Y differs in 767/800 entries
  by <= 1.4e-15: the data data_algo.mat written by gen_data.mod (a stoch_simul simulation) in the same chain differs.
- With Octave's data_algo.mat: first different x at call 154 (a csminit step of size 1e9 from a singular Hessian). Replay on
  Octave's values diverged at call 153; mr_hessian dumps: hh_mat equal, ihh = A'*(hh_mat\\A) differs in the 2nd and 3rd calls, where
  hh_mat is symmetric with rcond 5e-23. Checked in Octave 8.4: hh_mat\\A equals the LU solution (and matrix_type(.,'positive definite')
  gives the same), i.e. fsolve's Cholesky branch falls back to LU when rcond + 1 == 1. omldivide now does that. Replay: all 833
  calls, fval -1276.8301100313415 = Octave's. Natural run (Octave mode, Octave's data): all 1046 calls identical, log density
  1276.8301100313415, funcCount 833 = Octave's (before: 1276.4160 default mode).
- Data chain: with the gen_data.mod run by JDyn in the same folder (as the acceptance chain does) the data differed (above). Octave
  mode now simulates as simult_.m at order 1 (deviations, epsilon = ghu*ex' (dgemm), ghx*yhat (dgemv), ys added at the end), with
  Octave's chol of Sigma_e (dpotrf 'U') and the draws' product by reference dgemm; the shocks' stderr^2 is pow (the driver's
  `(0.05)^2`) in both modes. Result: the chain gen_data -> algoH1 in Octave mode: all 1046 calls identical, log density
  1276.8301100313415, funcCount 833 = Octave's.
### estimation/fs2000 (newrat, then additional_optimizer_steps=[4] csminwel) -- mode exact in Octave mode
- Traced on the file's first estimation with mh_replic=0 (the MCMC part not traced): newrat stage 2161 calls identical; Dynare then
  evaluates the Hessian (hessian.m, 91 calls) after each optimizer stage (the Hessian block is inside the loop over optimizers in
  dynare_estimation_1.m) while JDyn computes it once after the last stage; these calls do not feed the next stage (csminwel starts
  from 1e-4*I). Skipping them, the csminwel stage's 138 calls are identical; the final mode and log posterior = Octave's
  (-1214.303860; before: 6e-5 apart in default mode). Not changed: the intermediate Hessian (no effect on any result).

## Octave mode: cost
One likelihood evaluation at the initial values (200 repetitions, no steady-state reuse): fs2000 0.67 ms (default) vs 2.49 ms
(Octave mode); est_opt_nk 0.17 vs 0.44 ms. The difference: ccall/allocation per reference product in the Kalman filter and the
solver; not optimised. Octave mode stays opt-in (JDYN_OCTAVE_EXACT=1 / set_octave_exact!(true)); pieces that are free are on in both
modes (optimisers' bookkeeping: csminit, bfgsi, newrat/mr_hessian/mr_gstep operators, norms; glibc log/exp/pow in the model
functions, the prior densities and the Kalman forecast-error terms; set_all_parameters' order; Weibull fminbnd/fzero; loglinear
scaling; univariate contributions; det<0 and Fi<0 handling).

## Item 5: diffuse-smoother mismatch class -- cause found (report only; no behaviour change)
kalman_filter_smoother/fs2000_smoother_only_ns (three estimations with diffuse_filter; the last one kalman_algo=4, the univariate
diffuse smoother missing_DiffuseKalmanSmootherH3_Z.m): JDyn's smoothed and updated variables differ from Octave's mostly in period
1 (updated variables up to 1.6e-2, smoothed 8e-3, Init_State 2e-3).
- Traced: Octave's missing_DiffuseKalmanSmootherH3_Z.m was wrapped to save its inputs and outputs. JDyn's port
  (`_smoother_univariate`) fed Octave's inputs reproduces Octave's outputs (alphahat, a, alphahat0 to 1e-15; d = 1 both): the port
  is right. JDyn's own inputs (hook `JDyn._SMOOTHER_TRACE[]`, Octave mode so that T, R are bit-equal): after the order_var
  permutation T, R, Z identical, Pstar to 1.5e-17, but Pinf has ONE diffuse state where Octave's has TWO (DR positions 12 and 13).
- Cause: compute_Pinf_Pstar.m keeps a unit root k in Pinf only if norm(QT(mf,:)*ST(:,k)) >= 1e-8, computed on the Schur vectors of
  T. This model has a double unit root (|eig| 1.0000000000000018 and 1.0000000000000002), so the basis of that 2-dimensional
  invariant subspace, and with it the test, depends on how the Schur form is computed. Dynare calls compute_Pinf_Pstar on T in DR
  (order_var) order; JDyn calls it on T in its own (declaration) state order. On Octave's DR-ordered T, JDyn's compute_Pinf_Pstar
  gives Octave's Pinf (both diffuse states, to 1e-14); on its declaration-ordered T it drops one.
- Possible fix (needs Jacob's go-ahead, behaviour change): call compute_Pinf_Pstar on the DR-ordered system (and in Octave mode with
  Octave's schur/ordeig/ordschur), mapping the result back. The other files of the class (fs2000a, algo4, ..._initial_state) were not
  traced: fs2000a/algo4 also inherit a mode from the chain; kalman_initial_state/... is, per pydyn, a Dynare defect JDyn corrects.

## Checks (after the 18:27 restart)
- Targeted files in the dev runner at the current branch: test_parity6, test_optimizers, test_optimizers_exact (csminwel Cliff now
  asserts bit identity), test_refusals2, test_loglinear, test_parity5, test_parity3_loglinear, test_fidelity1: all pass.
  test_estimation: 4 failures found and fixed: log_likelihood_contributions returned the (period x observable) univariate terms
  after the newrat change; now only newrat's objective asks for them (with_lik=:opg). After: 2263 pass, 1 broken (pre-existing).
- Full suite and sweep: waiting for the machine (main session's suites running).

### fs2000_ML_loglinear (item 2's second file) -- DONE in Octave mode
- Trace (Octave mode): all calls aligned up to 798, one penalty different before: call 39, Octave info 26 (resol.m: loglinear and a
  steady-state value < 1e-16; penalty sum(ys(ys<1e-16).^2)), JDyn info 6 (it went on to the complex Jacobian), and JDyn's real path
  rejected such points with info 22 / 0.1 (porting error, both modes). Now LoglinearError carries resol.m's penalty and code 26
  (threshold 1e-16 as resol.m), and the complex path checks it before stochastic_solvers.
- Then one f 1 ulp off at call 1388: stage dump: Y = data - log(SteadyState) differed in 164/384 entries: the loglinear steady state
  was logged with Julia's log; now glibc's (both modes).
- After: all 2138 calls identical; log density 1204.1185882279585, funcCount 2064 = Octave's.
- Default mode, for the record: fs2000_ML now ends at 1204.2038 (2534 calls) and fs2000_ML_loglinear at 1204.2950 (before: 1193.93 /
  1192.77, the second basin): the default-mode fixes (newrat operators, glibc functions, penalties) changed the path; not Octave's
  path (the likelihood's last bits still differ there).
### Other optimizer files in Octave mode (checked, not in the item list)
- optimizers/fs2000_8 (simplex), fs2000_2 (simulated annealing): log density and funcCount = Octave's (1222.2779904390766 / 4538;
  1210.7401769733056 / 13201).
- optimizers/fs2000_4 (csminwel) and fs2000_101 (solvopt): the first estimation (and its Hessian) makes Octave's calls to the last
  bit (446 + hessian, 1895 + hessian); the second estimation of each file uses analytic_derivation, which JDyn honours with numerical
  derivatives (documented), so it parts at its first gradient by design; the file's reported (last) optimisation differs.

## Summary at the wrap-up (end-of-week review)
| item | status | evidence |
|---|---|---|
| 1 csminwel Cliff tolerance | DONE, 1e-12 restored (asserts bit identity) | 439/439 calls and end point identical (Octave's norm, reference dgemv/ddot, glibc pow in csminit/bfgsi) |
| 2 fs2000_ML / _loglinear newrat | DONE in Octave mode | 1396/1396 and 2138/2138 calls identical, end points = Octave's (1203.837021899198; 1204.1185882279585); test_fidelity1 |
| 3 fminunc | DONE in Octave mode | fs2000 350/350, NK 1430/1430 calls, exitflags and end points identical; test_fidelity1 |
| 4 newrat paths | DONE in Octave mode for fs2000_5 (estimations 1,3,4), estimation/fs2000 (newrat + csminwel), algoH1 (with gen_data chain) | call-for-call identical; the only part not replayed: analytic_derivation estimations (numerical in JDyn by design) |
| 4 simpsa fs2000_10 | DONE in Octave mode with replicate_dynare_bugs | 12976/12976 calls; default corrects Dynare's simpsa bug by design |
| 4 CMA-ES fs2000_9 nondeterminism | source found (fixed in parity6: global RNG) | identical across runs; Octave mode = Octave to the last bit |
| 5 diffuse smoother class | cause found, not changed (needs go-ahead) | Pinf of the double unit root depends on the state order given to compute_Pinf_Pstar |
Open: full suite and acceptance sweep on this branch (the main session runs them on the merged tree); the Octave-mode speed (2.5-4x
slower per likelihood, not optimised); item 5 fix; estimation/fs2000's MCMC part not traced; fs2000a/algo4/_initial_state not traced.
Decisions for Jacob: (1) whether Octave mode should be the default, or on in the acceptance runner (as pydyn's runner does);
(2) item 5's fix (DR-ordered compute_Pinf_Pstar); (3) default-mode end points moved for fs2000_ML (1193.93 -> 1204.20) and
fs2000_ML_loglinear (1192.77 -> 1204.30): closer to Dynare's basin but not its path (expected verdict changes in the sweep).

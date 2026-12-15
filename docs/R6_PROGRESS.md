# Round r6 (pydyn parity): progress

Branch r6 (from origin/main 3e0195c). Tests: test/test_r6.jl (in runtests.jl). Octave 8.4 / Dynare 7.2 is the ground truth for every item; fixtures in test/data/r6.

## (a) estimation-init-logged-steady-state (registered bug)
calib_smoother, `prior` and a direct dynare_estimation_init call after stoch_simul(loglinear) start the steady-state solve from the logged steady state; only dynare_estimation.m undoes it.
Default: undone, with a dynare_bug warning. replicate_dynare_bugs: the logged guess is kept, options_.logged_steady_state stays 1, Octave's stop is reproduced (NaN: "The steady state has NaNs or Inf."), and on a converging model the steady state is bit for bit Octave's (lsConv), smoothed in logs.
Not reproduced: a far guess where Octave's trust region wanders to a spurious root (lsFar2). First divergence traced: iteration 1 of the second block, xx = [1.76 -70.49 0]: Octave's residual is a complex number times exactly 0, narrowed to real and finite; JDyn's compiled residual gives NaN for a negative base with a fractional exponent. JDyn stops with "Impossible to find the steady state" instead of Octave's info 26. A general complex-arithmetic limitation of compiled residuals, not part of r6.
Smoothed values match Octave to about 1e-12, not bit for bit (last-digit smoother differences not traced).

## (b) duplicate start evaluation
posterior_mode skips the evaluation at x0 when initial_estimation_checks evaluated at the same point (any model). Octave call sequence on an ordinary estimation (mode_compute=4, additional_optimizer_steps=[4], instrumented dsge_likelihood): 533/533 calls bit-identical. Found on the way: Dynare computes the Hessian after every optimiser stage and evaluates the likelihood once more for the Laplace approximation; both are now reproduced (numerical Hessian only: not newrat with flag other than 1, not analytic_derivation, not mode 6).

## (c) Dynare's error table and stop rules
dynare_errors.jl: get_error_message / print_info as data (99 plain codes, templated 2, 7, 8, 20, 21, 51), tested against an Octave 8.4 TSV (codes 0..1000, linear 0/1): 2009 checks. pydyn's fixture was not available locally; the fixture is ours.
- initial_estimation_checks stops with Dynare's message unless the global noprint is set (then it continues, as Octave does).
- check reports codes 3/4 and continues, stops on the others (code 5 classified from the source, not Octave-verified).
- failed steady-state search: info = [20, resid'*resid] at the returned point (22 if NaN); the penalty goes into the objective.
- osr: Octave 8.4 does NOT stop at a failed initial evaluation: osr/run.m:136 tests `info~=0` on a vector that contains a 0, so print_info is never reached (believed Dynare bug, not registered). JDyn warns and continues as Octave; the objective's exit_flag is always 1 (JDyn's csminwel call fixed accordingly).
Not done: stoch_simul still throws JDyn's own BK message texts.

## (d) fsolve
`matlab/fsolve_octave.jl` is a port of Octave 8.4's fsolve.m (dogleg trust region, scaling, Jacobian "on", Updating, FinDiffType, output struct). The generic root finder is removed. Unsupported options (MATLAB-only names, OutputFcn, ComplexEqn on, Updating on with n > 10 (qrupdate), cell {fcn,jac}) are refused.
Octave mode: 9 probe problems 9/9 bit-identical (results, iterations, function-call counts); collard_2001 helper (2 calls), example3 helper (2), RBC_MoM helper (3): values and call counts identical. First divergence found in the Updating case: Julia's sin differs by 1 ulp from glibc's; sin/cos/tan are now glibc's (as exp/log already were). Non-Octave mode agrees to the last digits with the same counts.

## Follow-up (after 87cf894)

### test_estimation.jl line 138 "Unexpected Pass": not an r6 change
A fresh Julia process gives the same result at 3e0195c, 9aa0235, c0b7e68, 7b43550 and HEAD (log_likelihood 1150.9445, the draw at rho = 0.999999 accepted, @test_broken stays broken; test_estimation passes in a fresh runner). The flip appeared only in my long-lived dev runner: an earlier test_discretion run had errored between `set_octave_exact!(true)` and its restore, leaving Octave mode on, and in Octave mode the draw is rejected with "4 unstable roots" (which is what Dynare does). Mechanism, verified: `set_octave_exact!(true)` in a fresh process gives -Inf with the 4 unstable roots. Nothing to change in the test.

### (a) smoothed values: now bit for bit
Traced call by call (lsConv, calib_smoother after stoch_simul(loglinear)): ghx, ghu, ys, Pstar (Lyapunov), T, R, Q and the data were already identical to Octave's (as multisets: the smoother's state order differs). First divergence: P(:,:,2) = T*P*L' + QQ at t=1, 5e-15 relative: OpenBLAS's summation order against Octave's BLAS. Two causes, both fixed in Octave mode only: (1) the stationary forward and backward recursions of `_smoother_multivariate` use `omtimes` (Octave's dgemm/dgemv); (2) the smoother runs on the state vector in decision-rule order (dr.order_var), as DsgeSmoother.m does, and the results are re-indexed back (`_smoother_multivariate_dr`). Replay evidence: with declaration order and Octave's products 27 of 30 smoothed values of c matched, with the dr order 30 of 30. Now SmoothedVariables c, k and SmoothedShocks e are identical to Octave in all 30 periods (test a). Scope: stationary multivariate smoother without diffuse part, no heteroskedastic_filter; the diffuse, univariate and V/PK branches are not converted.

### Open limitation: lsFar2 (complex power narrowing to a finite real)
Octave 8.4 solves the static model from the logged guess [1.8718 4.3820 0.6931] to the spurious root [7219 -288760 0] and then stops with info 26. First divergence, in the second trust-region block (c, k with a = 0 solved first): iteration 1, xx = [1.7624524445323311 -70.494200371647196 0]. Octave's residuals there are [0.019716844053185856 9.7435241144694373e-05]: k < 0, `k^(alpha-1)` is complex, multiplied by the exact 0 of `a` it narrows to a real 0. JDyn's compiled residual gives NaN for a negative base with a fractional exponent, so every trial step is rejected and it stops with "Impossible to find the steady state". Not fixed: it needs complex arithmetic in the compiled residuals.

### stoch_simul and the other print_info sites
stoch_simul (and check) raise get_error_message's text from dynare_errors.jl (e.g. "Blanchard & Kahn conditions are not satisfied: indeterminacy."), also in the info of the function form; the tests asserting JDyn's wording were updated. Estimation, prior, osr and steady-state failures already used the table.

### New shared bug ids (pydyn's ids; pydyn's text was not readable here, each verified against Dynare 7.2 sources)
- `solvopt-one-parameter`: registered. solvopt.m returns before f is set for n = 1; Octave 8.4 on data/r6/solvopt1/sv.mod prints the SolvOpt message and stops with `'f' undefined near line 1, column 13`. Replicate: same stop. Default: message, optimisation skipped (exitflag -2), the run goes on.
- `posterior-draw-qz-retry`: registered. prior_posterior_statistics_core.m:229-234 calls compute_decision_rules(M_,opts_local,oo_) (3 of 6 arguments) after loosening qz_criterium. JDyn had no retry (a failing draw stopped with "unable to smooth"). Replicate: stops with "'endo_steady_state' undefined" (from the source; not run end to end in Octave). Default: the retry is made as intended (qz_criterium = 1 + (qz-1)*10), a draw that still fails stops as before.
- Not reachable, adopt when the path is ported: `tarb-gmhmaxlik-full-prior-vector` (TaRB with mode_compute other than 4 is refused), `aim-code-to-info` (no AIM port), `ep-first-order-guess-empty-qz-criterium` and `ep-first-order-guess-noprint` (ep.use_first_order_solution_as_initial_guess is refused).

### osr/run.m:136
Not registered (decision with Jacob); Octave's behaviour is kept.

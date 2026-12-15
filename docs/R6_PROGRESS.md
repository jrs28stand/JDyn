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

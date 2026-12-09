# analytic progress log (branch analytic from main 815a74c)

Task (Jacob, 9 Dec 07:25/07:45, agreed with pydyn; supersedes the 2 Dec decision): port Dynare 7.2's analytic derivatives
Octave-exactly, including the analytic Hessian (`analytic_Hessian='full'`), so that `analytic_derivation` is fully analytic.
Rules: /home/claude/work/tools/docs/round4-common-rules.md. Runner /tmp/jr-analytic; acceptance ACCEPT_TAG=analytic,
out /home/claude/accept_analytic (helper /tmp/ana/acc.sh <ids>; verdict rows /tmp/ana/v.py).

Octave reference harness: /tmp/ana/dyn (Dynare 7.2 tree, matlab/ copied and traced: dsge_likelihood.m is a wrapper around
dsge_likelihood_orig.m that saves every evaluation to $AD_DUMP/ad_NNNNN.mat (x, fval, info, DLIK, Hess, the analytic_deriv_info
cell ADI, Pstar, and get_perturbation_params_derivs's intermediates PPD incl. d2ys, d2g1, x2x, d2KalmanA, d2Om) and a line per
call to calls.txt; +osr/objective.m wrapper logs x|loss|df to osr_calls.txt); run with /tmp/ana/octrun.sh <dir> <modbase> <dumpdir>.
Tools: /tmp/ana/tools/cmpdump.jl (every analytic call of a dump), t3.jl (OSR call sequence), t4.jl (full Hessian + intermediates).

## Code
- JDynCore/src/analytic_derivation.jl (new): params-derivs from the preprocessor's Julia output (StaticParamsDerivs.jl /
  DynamicParamsDerivs.jl, same expressions as the .m files; split per output, `T` allocated, compiled into the model module with
  Octave's ^/exp/log), Octave 8 qz, sylvester3/3a, get_perturbation_params_derivs order 1 (mode 0) and its d2flag part,
  compute_analytic_derivation_info (first and second derivatives), kalman_filter/_ss + computeDLIK/computeDKalman/computeD2Kalman,
  univariate filters (+_ss, computeDLIK/computeDstate, with and without second derivatives, augmented state), priordens
  derivatives (x.^2/x.^3 of vectors as x.*x(.*x)), analytic_score / objective_score / analytic_hessian_full, OSR analytic objective.
- estimation.jl: options analytic_derivation/analytic_Hessian stored; mode 3 (fminunc GradObj), 4 (csminwel analytic grad,
  bug csminwel-analytic-gradient), 5 (newrat analytic branch, f_analytic 1e-7), 101 (solvopt exact gradients); Hessian at the
  mode = analytic_hessian_full whenever analytic_derivation (dynare_estimation_1.m:269).
- optimizers.jl (newrat analytic), solvopt_dynare.jl (app=0 branches), optimal_policy.jl (osr analytic + csminwel gradient).
- dynare_bugs.jl: csminwel-analytic-gradient, ad-presample-score, ad-initial-covariance, ad-measurement-error-score,
  ad-calibrated-shock-covariance, ad-univariate-correlation.

## Stage 1: first-order analytic derivatives -- done (evidence)
- fs2000_3 trace: all 334 analytic evaluations (fval and DLIK) identical to Octave's (cmpdump.jl).
- OSR osr_objective_correctness_anal_deriv: all 610 osr.objective calls (x, loss) identical (replicate_dynare_bugs=true).
- Bug found by test: univariate derivative filters kept `oldK = vec(K)` aliasing the in-place K, so notsteady fell to false after
  period 2; fixed (copy).
- Acceptance (11:30): optimizers/fs2000_3 wrong -> match (123), fs2000_101 partial -> match (123), fs2000_5 match (123, still),
  OSR anal_deriv excluded -> match (34); fs2000_4 port-error (csminwel gradfcn 5-tuple) fixed: partial -> match (123) (12:10).
- Stage-1 message sent to main (12:10).

## Stage 2: analytic Hessian -- implemented
- fs2000_3 call 778 (analytic_Hessian='full'): Hessian identical to Octave's to the last bit, d2ys/d2KalmanA/d2Om/x2x/d2g1 too.
- test/test_analytic.jl: pydyn's 7 Octave reference cases (test/data/analytic): multivariate cases bit-equal score and Hessian.

## mode_compute=1 (fmincon) -- ported for analytic_derivation
- Under Octave with analytic_derivation Dynare calls the optim package's fmincon with optimset('GradObj','on','TolX',1e-7): the
  lm_feasible backend (fmincon_lm_feasible in analytic_derivation.jl: __lm_feasible__.m, cpiv_bard.m, gjp.m; eig as dsyev /
  dgeevx). Without analytic_derivation (active-set, octave_sqp + __qp__) still refused.

## analytic_derivatives/fs2000_analytic_derivation(_diag_H)
- Call-by-call (/tmp/ana/tools/t9.jl: distinct objective points of a dynare() run vs the Octave dump): first divergences found and
  fixed: (1) the analytic Hessian at the cmaes mode has an exact zero on the diagonal (corr gp_obs,gy_obs at its bound): JDyn's
  dynare_inverse_hessian threw (complex sqrt, Julia inv of NaN); now Octave's real sqrt and NaN fill; (2) point 2169: corr at
  exactly -1, Octave's chol (dpotrf 'U') fails, Julia's isposdef succeeded: ispd uses Octave's chol in Octave mode.
- After: fs2000_analytic_derivation all 5290 distinct points identical (x, fval), _diag_H all 1976; the full Hessian at Octave
  call 534 identical to the last bit.

## Calibrated shock covariances (12:40-13:00)
- Dynare's set_all_parameters.m:125 (check_for_calibrated_covariances): with estimated correlations, calibrated nonzero shock
  covariances of other pairs are kept constant (not rebuilt from the stds). Estimation now has `calibrated_cov` (set next to
  calibrated_cov_ME) and _covariances restores them. ad-calibrated-shock-covariance (Dynare's dSigma_e/d2Sigma_e still move
  them) is corrected inside the derivatives via `fixed_cov`. Test: a 3-shock model, score and Hessian columns vs differences,
  replicate_dynare_bugs differs.
- OSR opt_algo=1 with analytic_derivation: Octave runs the lm_feasible fmincon (options replaced by GradObj/TolX), now the port
  instead of the BFGS stand-in. optimal_policy/OSR/osr_example: excluded on main -> wrong (stand-in) -> match (32). Test added.
- Regression batch (single ids, 12:35): osr_obj_corr_algo_4 match, fs2000_4_with_optim match, fs2000_9 match,
  correlated_errors/fs2000_corr partial (as main), fs2000_1 refused (mode 1 without analytic, as before);
  likelihood_from_dynare/fs2000(ns)_corr_ME refused only because a single-id run lacks the data file the chain's first mod writes
  (no analytic_derivation in those mods; main: wrong on dr.ys, unrelated).

## Open
- Octave mode: Julia-output g2/g3/static g2 run with the translated (.m) first-order temporaries; equal for fs2000, a latent risk
  for models whose MATLAB/Julia temporaries differ.

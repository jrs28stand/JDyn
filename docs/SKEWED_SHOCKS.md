# Skewed shocks and the pruned skewed Kalman filter

What Dynare 7.2 does with skew normal shocks, ported from pydyn: `JDynCore/src/skew_normal.jl` (the closed skew normal distribution, Dynare's
`matlab/distributions`), `skewed_kalman.jl` (filter and smoother, `matlab/kalman`), `results_skew.jl` (commands, estimation, functions for MATLAB lines).

## Use

```
shocks;
var e; stderr 0.5;
skew e = -0.6;                       // skewness coefficient, between -0.9953 and 0.9953
end;
stoch_simul(order=1, periods=1000);  // draws from the skew normal distribution
estimated_params;
stderr e, 0.5, 0, 5;
skew e, -0.6;                        // initial value, bounds and priors as for the other parameters
end;
estimation(datafile=mydata, kalman_algo=5, smoother);
```

From Julia:

```julia
ws = dynare("model.mod")
ws.M_.Skew_e                                             # rows i, j, k, value
JDyn.set_shock_skew!(ws.model, "e", -0.3)                # Dynare's set_shock_skew_value; stoch_simul!(ws, ...) or estimation!(ws, ...) then use it
est = Estimation(ws.model; kalman_algo=5)
JDyn.log_likelihood(est, est.x0)
c = JDyn.csn_update_specification([0.25;;], [1.0 1.0 1.0 -0.6])     # the distribution itself
JDyn.rand_multivariate_csn(1000, c, JDyn.OctaveRNG(0))
```

- `M_.Skew_e` holds the coefficients, `M_.csn` the parameters of the distribution (written by `stoch_simul` with `periods` and by the estimation command).
  `set_shock_skew_value` and `get_shock_skew_by_name` work in MATLAB lines. The shocks have mean zero and the variance of `M_.Sigma_e`.
- Skewed shocks must be uncorrelated and without co-skewness. Co-skewness (`skew e, u, v = 1;`) can be declared, but simulations and estimation stop, as in Dynare.
- Estimation needs `kalman_algo=5`. Maximum likelihood, the optimisers and samplers, Laplace approximation, posterior moments and IRFs, the smoother,
  `shock_decomposition` and `calib_smoother` work. Estimated coefficients are in `oo_.<...>.shocks_skew` and `estim_params_.skew_exo`.
- Options: `skewed_kalman_prune_tol` (default 0.01: skewness dimensions whose correlations are smaller are dropped), `skewed_kalman_mvnlogcdf`,
  `skewed_kalman_rank_deficiency_transform`, `lik_init` 1, 2, 4, 5, `presample`, `prefilter`, `kalman_tol`, `rescale_prediction_error_covariance`; as options of the
  statement or as `options_.skewed_kalman.<name> = ...` lines.
- In MATLAB lines: `csn_update_specification`, `csn_mean`, `csn_variance`, `csn_quantile`, `csn_prune_distribution`, `csn_statespace_linear_transform`,
  `rand_multivariate_csn`, `gaussian_log_mvncdf_mendell_elston`.

## Missing observations

Dynare has no skewed filter for them: its likelihood ignores the skewness and its smoother returns NaN. JDyn's filter and smoother handle both, and **warn once in each
run that the result differs from Dynare's on purpose** (`skew-missing-data`).

A closed skew normal vector stays one when some of its elements are left out, so a period uses the rows of the variables observed in it; a period without observations is a
prediction only and adds nothing to the likelihood. Nothing is approximated beyond what the filter does with complete data. The smoother's backward pass does not use the
observations, so smoothed variables and shocks exist for every period; the smoothed measurement error of a missing observation is NaN.

## The initial covariance matrix

`lik_init=1`: the stationary covariance in period 0, then a prediction. For `lik_init=2`, `4` and `5` Dynare's matrix belongs to the prediction for period 1, but its
skewed filter predicts once more (`skew-lik-init-double-prediction`). JDyn:

- `lik_init=4`: starts in period 0 from the covariance of the updated state in the steady state of the filter, whose prediction is Dynare's matrix. The shocks of period 1
  keep their skewness. The initial state (`Init_State`) differs from the ordinary smoother's, which takes the matrix of period 1 for period 0 as well.
- `lik_init=2` with `Harvey_scale_factor=0`: starts from the known state; the shocks of period 1 keep their skewness.
- `lik_init=2` otherwise, and `lik_init=5` with unit roots: the state in period 1 is normal with that matrix, without a prediction, and the shocks of period 1 count as normal.
- `lik_init=5` without a unit root is `lik_init=1`.

`generate_trace_plots(1)`, `trace_plot(options_,M_,estim_params_,'StructuralShock',1,'e','e','e')` and `mh_autocorrelation_function(...)` with the same arguments draw the draws
of a skewness coefficient (`dynare(file; plots=true)`; with `options_.TeX` also Dynare's `.tex` loader).

## Accuracy and speed

In Octave mode the distribution functions, the filter, the smoother and the results of the 18 reference models (`test/ref_skew`: calibration, estimation with every `lik_init`,
missing data, measurement error, nonlinear simulations with skewed draws) equal Octave's bit for bit. In the default mode the log-likelihood of the example of Ireland (2004)
agrees with a computation in 256-bit arithmetic to 1e-13; with `lik_init=2` (initial variances of 10) and `lik_init=4` to about 1e-8, as the ordinary filter does.

In the default mode the filter takes other steps that are equal but for rounding: the state variables come first and the zero columns of the transition matrix take part in no product;
the inverse of the prediction's covariance matrix is a generalised inverse from a pivoted Cholesky factorisation instead of an SVD (the rows it multiplies lie in the row space of
that matrix, so the choice does not matter); the approximation of Mendell and Elston works on unscaled covariances, one column at a time.

One likelihood of Ireland (2004), solution of the model included, with the default pruning (one thread, on a machine that ran other work):

| observations | JDyn | JDyn, Octave mode | pydyn | ordinary filter, no skewness (JDyn) |
|---|---|---|---|---|
| 40 | 1.7 ms | 4.9 ms | 3.2 ms | 0.13 ms |
| 93 | 3.8 ms | 12 ms | 7.4 ms | 0.13 ms |

Octave takes 249 ms for the 40 observations (pydyn's measurement).

## What is refused

- By Dynare and JDyn, with `kalman_algo=5`: `smoother_redux`, `smoothed_state_uncertainty`, `forecast`, `filter_covariance`, `filter_decomposition`, `filtered_vars`,
  `filter_step_ahead`, `heteroskedastic_filter`, `analytic_derivation`, `fast_kalman_filter`, the diffuse filter in estimation, `sensitivity`.
- Skewed shocks with another `kalman_algo` in `estimation`, `calib_smoother`, `identification`, `sensitivity`.
- `identification` and `method_of_moments` with an estimated skewness: Dynare stops with a nonconformant-arguments error.
- OccBin with `kalman_algo=5` (Dynare runs the piecewise Kalman filter for normal shocks), and estimated initial states with `kalman_algo=5`.

JDyn warns, and gives Dynare's numbers, where Dynare takes no account of the skewness: particle filters (`order>1`), `dsge_var`, `conditional_likelihood`,
`calib_smoother(diffuse_filter)`, `method_of_moments`, theoretical moments at order 2 and 3, the decision rules at order 3, impulse responses above order 1, `extended_path`.

## Dynare bugs

Corrected by default, with a warning once in each run; `replicate_dynare_bugs=true` gives Dynare's results. The README has a section on each: `skew-missing-data`,
`skew-filter-initial-state`, `skew-lik-init-double-prediction`, `skew-smoother-rounding`, `skew-calib-smoother-stale`, `skew-overwrite-keeps-skewness`, `skew-mvncdf-columns`,
`skew-mvncdf-scaling`.

Not bugs: theoretical moments at orders 2 and 3 and the decision rules at order 3 assume a zero third moment (a missing feature: Dynare's numbers and a warning);
`options_.debug=true` stops Dynare's filter (`Gamma_t_t` undefined), JDyn runs.

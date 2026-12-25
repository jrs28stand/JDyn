# Bayesian VARs a la Sims (`bvar_density`, `bvar_forecast`, `bvar_irf`)

A port of Dynare 7.2's toolbox `matlab/+bvar` by way of pydyn (`JDynCore/src/bvar.jl`).

## Use

In a `.mod` file, with or without a model block:

```
varobs dx dy;
bvar_density(datafile = bvar_sample, first_obs = 20, bvar_prior_train = 10) 8;   // log densities with 1 to 8 lags
bvar_forecast(forecast = 10, bvar_replic = 2000, nobs = 200) 8;                  // 8 lags
bvar_irf(8, 'Cholesky');                                                         // or 'SquareRoot'
```

In MATLAB lines of the file: `bvar.density(8)`, `bvar.forecast(8)`, `bvar.irf(8, 'Cholesky')` and
`[ny, nx, posterior, prior, forecast_data] = bvar.toolbox(8)`.  From Julia:

```julia
ws = dynare("model.mod")
ws.oo_.bvar.log_marginal_data_density
ws.oo_.bvar.forecast.with_shocks.Mean.dx
```

Every option of the grammar counts: `datafile`, `xls_sheet`, `xls_range`, `first_obs`, `nobs`, `presample`, `prefilter`, `constant`,
`noconstant`, `bvar_prior_tau`, `_decay`, `_lambda`, `_mu`, `_omega`, `_flat`, `_train`, and for the forecast `forecast`, `bvar_replic`,
`conf_sig`.  `bvar_irf` reads `options_.irf`, `options_.bvar_replic` and `options_.bvar.conf_sig`.  `options_.loglinear` takes logs of the data.

## Results

As in Dynare: `oo_.bvar.log_marginal_data_density`, `.posterior{nlags}`, `.prior{nlags}`,
`.forecast.{with_shocks,no_shock}.{Mean,Median,Var,HPDsup,HPDinf}`, `.forecast.rmse`,
`.irf.{Mean,Median,Var,Upper_bound,Lower_bound}.<variable>.<shock>`; all draws in `<fname>/bvar_forecast/simulations.mat` and
`<fname>/bvar_irf/simulations.mat`; the forecast figure in `<fname>/graphs` (with `plots=true`).  The impulse response figures are shown
and not saved, as in Dynare.

## Accuracy

In Octave mode `oo_.bvar` is bit-identical with Dynare under Octave 8.4 on both test files (`bvar_a_la_sims/`) and on the cases of
`test/test_bvar.jl`.  The default mode draws the same random numbers in the same order and agrees to 1e-8 or better on those cases.

## Differences and refusals

- `nograph` is obeyed; Dynare draws the figures of the toolbox in spite of it.
- With `loglinear` and negative data JDyn stops; Octave goes on with complex numbers.
- `nobs` or `first_obs` as a vector is refused: a BVAR has one sample.
- `bvar.graph_init` is not offered to MATLAB lines.
- The number of lags is read from the text of the `.mod` file (the preprocessor's JSON does not have it), so `JDyn.load` alone does not
  run these statements: use `dynare`.

## Places where Dynare 7.2 looks wrong

Corrected by default and reproduced with `replicate_dynare_bugs=true`; each warns once per run and has a section in the
[README](../README.md#dynare-72-bugs).

| Id | Dynare 7.2 |
|---|---|
| `bvar-irf-impact-not-transposed` | `bvar_irf` starts the recursion from the lower Cholesky factor, whose columns are the shocks, while the recursion carries on rows |
| `bvar-irf-fields-swapped` | `oo_.bvar.irf.<stat>.<variable>.<shock>` holds the response of `<shock>` to the shock in equation `<variable>` |
| `bvar-one-draw-too-many` | `bvar_forecast` makes `bvar_replic + 1` draws and picks the bounds as if there were `bvar_replic` |
| `bvar-explosive-share-percent` | the message of `bvar_forecast` prints a share (0.125) and calls it percent |
| `bvar-one-period-forecast` | with `forecast = 1`, `Mean` and `Median` (with shocks) and `Var` hold one number per draw |
| `bvar-prefilter-realized-values` | with `prefilter` the RMSE compares forecasts of demeaned series with series in levels |
| `bvar-first-obs-needed` | without `first_obs` every command stops |
| `bvar-one-dummy-block` | one variable, one lag and `bvar_prior_omega = 0` stop in `varprior` |

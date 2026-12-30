# Markov-switching SBVARs (`ms_estimation`, `ms_irf`, ... and `sbvar`)

JDyn's port of Dynare 7.2's `matlab/ms-sbvar` toolbox (from pydyn's `pydyn/ms_sbvar`): the files `JDynCore/src/ms_sbvar*.jl`.

## The C programs

The `ms_*` commands run Dynare's own C programs (Daniel Waggoner and Tao Zha, GPL-3.0-or-later), each as a process of its own. On x86_64 Linux JDyn downloads
them when they are first needed (the lazy artifact `msbvar`, 3 MB; they are linked statically and need nothing on your machine). On other systems, or to use your
own, build them once:

```
JDynCore/deps/msbvar/build.sh /path/to/dynare-7.2
```

It needs gcc and g++ (C++20), BLAS and LAPACK and the Boost headers (Debian, Ubuntu: `libboost-dev libblas-dev liblapack-dev`); 20 seconds.
JDyn looks for the programs in the folder named by `JDYN_MSBVAR_DIR`, then in `deps/msbvar`, then it takes the downloaded ones. There are none for Windows and
macOS yet; `sbvar` and `svar_global_identification_check` work without them.

The sources are compiled as they are, with Dynare's flags, but for one line: the vector of the filtered probabilities is one element too
short, which stops Octave with a segmentation fault for every other sample length. `host.cc` and `stub/modify_for_mex.h` stand in for the
MEX gateway.

## Use

```
var Y Pie R;
varobs Y Pie R;
svar_identification; lower_cholesky; end;
markov_switching(chain=1, number_of_regimes=2, duration=2.5);
svar(variances, chain=1);
set_dynare_seed(5);
ms_estimation(datafile=msdata, freq=4, initial_year=1959, final_year=2005, nlags=4);
ms_simulation(mh_replic=1000);
ms_compute_mdd;
ms_compute_probabilities;
ms_irf(parameter_uncertainty);
ms_forecast;
ms_variance_decomposition(no_error_bands);
```

From Julia, with the options of the manual as keywords:

```julia
ws = dynare("model.mod")
ms_command!(ws, "ms_irf"; horizon=20, regimes=true, error_band_percentiles=[0.1, 0.5, 0.9])
ws.oo_.ms.Q
out = sbvar!(ws; datafile="msdata", freq=4, initial_year=1959, nlags=4)      # constant parameters
out["vlogY"]                                                                 # the log marginal data density
Q, A0, Aplus, Zeta = load_flat_file("model", dirname("model.mod"))           # one page per regime
```

MATLAB lines of a .mod file may call `[options_, oo_] = ms_irf(varlist, M_, options_, oo_)`, the other commands in the same way,
`initialize_ms_sbvar_options`, `sbvar(M_, options_)`, `svar_global_identification_check(options_)` and `load_flat_file(tag)`.

Results are where Dynare puts them: `oo_.ms.{A0,Aplus,Zeta,Q}`, `oo_.ms.{mueller,bridged}_log_mdd`; the files `init_`, `est_*_`,
`simulation_`, `mdd_t<k>_`, `smoothed_<tag>.out` ... and `<tag>.mat` next to the .mod file; `<tag>/IRF`, `<tag>/Forecast`,
`<tag>/Variance_Decomposition` with a `.mat` file each; figures and `.tex` files under `<tag>/Output`. `sbvar` writes `outm.mat`,
`outdata_a0dp_const.mat`, `outyrqm.prn` and `outactqmygdata.prn`; what it computes is also in `ws.state[:sbvar]`.

The random numbers of the C programs are the C++ library's `std::mt19937`, seeded with `options_.DynareRandomStreams.seed` (5489 when it is 0). `sbvar` and the
starting value of `ms_estimation` use the run's stream (Octave's generator with `random=:octave`), so another stream gives other last digits.

## Options

Every option of the grammar is acted on, except these.

| Option | What happens |
|---|---|
| `free_parameters` | refused: no code of Dynare 7.2 reads it |
| `cross_restrictions` | refused: Dynare stops with an error for every model |
| `sbvar`: `cms`, `ncsk`, `dummy_obs`, `real_pseudo_forecast` other than 0, `indxestima = 0` | refused: Dynare stops with an error |
| `no_bayesian_prior` | refused as in Dynare: `ms_estimation` stops at `H0multi`, `sbvar` at `H0invtld` |
| `sbvar`: options that no code of Dynare reads (`aband`, `alpha`, `beta`, `nstates` ...) and those of conditional forecasts (`eq_ms`, `ncms`, `tlindx` ...) | accepted with a warning |
| `restriction_fname` with a function of your own | refused; `upper_cholesky`, `lower_cholesky` and `exclusions` work |
| `duration = [vector]` | the preprocessor of Dynare 7.2 crashes on it; use one number and MATLAB lines: `options_.ms.ms_chain(1).regime(2).duration = 4;` |

Where JDyn differs from Dynare: `nograph` is obeyed; figures are JDyn's (`graph_format`), not MATLAB's; a tag with a space or a slash is
refused; the leftovers of the optimiser (`H.dat`, `g1`, `g2`, `g3`) are not written; `sbvar` prints the same quantities in another layout;
`load_flat_file` does not round to five digits.

## Markov-switching DSGE models

Dynare 7.2 has no estimation of them. `markov_switching(parameters=, number_of_lags=)`, `name.prior(...)`, `name.options(...)` and
`subsamples` are accepted with a warning and have no effect; `estimation_info` is not filled.

## Dynare bugs corrected

Each run that reaches one warns once; `replicate_dynare_bugs=true` gives Dynare's behaviour.

| Bug | What Dynare 7.2 does |
|---|---|
| [`ms-restrictions-variable-order`](../README.md#dynare-bug-ms-restrictions-variable-order) | the restrictions of `svar_identification` count the variables in the order of the `var` statement, the data are in the order of `varobs`: the wrong coefficients are restricted when the two differ |
| [`ms-labels-variable-order`](../README.md#dynare-bug-ms-labels-variable-order) | the same for the names in all figures |
| [`ms-transition-restrictions`](../README.md#dynare-bug-ms-transition-restrictions) | `markov_switching(restrictions=)` never reaches the programs (next section) |
| [`ms-mdd-negative`](../README.md#dynare-bug-ms-mdd-negative) | `ms_compute_mdd` reads a negative log density as -1 |
| [`ms-oo-replaced`](../README.md#dynare-bug-ms-oo-replaced) | every command replaces `oo_.ms`: the log densities are gone after the next command, and `maxparams` never arrives (JDyn keeps both; the warning comes only when a density would be lost; a new `ms_estimation` drops the log densities, as in Dynare) |
| [`ms-mean-center-ignored`](../README.md#dynare-bug-ms-mean-center-ignored) | `ms_compute_mdd(use_mean_center)` has no effect |
| [`ms-mdd-output-tag`](../README.md#dynare-bug-ms-mdd-output-tag) | `ms_compute_mdd(output_file_tag=)` writes under the simulation tag, over that run's file, and `oo_` gets nothing |
| [`ms-simulation-tag-ignored`](../README.md#dynare-bug-ms-simulation-tag-ignored) | `simulation_file_tag=` is checked and then ignored: the draws of `file_tag` are read |
| [`ms-forecast-data-rows`](../README.md#dynare-bug-ms-forecast-data-rows) | `ms_forecast(data_obs_nbr=)` cuts the percentiles at the wrong rows |
| [`ms-seed-zero`](../README.md#dynare-bug-ms-seed-zero) | without `set_dynare_seed` every run is seeded at random (JDyn: 5489) |
| [`ms-irf-variable-list`](../README.md#dynare-bug-ms-irf-variable-list) | `ms_irf ... Y;` stops (JDyn shows the variables named) |
| [`ms-check-with-cholesky`](../README.md#dynare-bug-ms-check-with-cholesky) | `svar_global_identification_check` stops after `upper_cholesky` or `lower_cholesky` |
| [`ms-variance-colours`](../README.md#dynare-bug-ms-variance-colours) | `ms_variance_decomposition(no_error_bands)` stops with nine variables or more |
| [`ms-regime-figures-overwritten`](../README.md#dynare-bug-ms-regime-figures-overwritten) | with `regimes` the forecast and variance figures of all regimes have one file name (JDyn adds `-regime-<k>`) |
| [`ms-forecast-figure-switch`](../README.md#dynare-bug-ms-forecast-figure-switch) | `sbvar(indxgforehat=0)` is not read |
| [`ms-tex-begin-figure`](../README.md#dynare-bug-ms-tex-begin-figure) | the `.tex` files have no `\begin{figure}` |

## Transition probabilities

Without `restrictions`, a regime can only be followed by itself or by a neighbouring regime, up and down with equal probabilities. This is deliberate (Sims,
Waggoner and Zha, FRB Atlanta Working Paper 2006-22, equation 2), although Dynare's manual does not say it: with three regimes or more JDyn notes it once.

`markov_switching(chain=1, number_of_regimes=3, duration=2.5, restrictions=[[1,3,0],[3,1,0]])` forbids the moves between regimes 1 and 3. The transitions that are
not named are then free, and the prior of staying is set for the number of moves left, so that the declared duration stays its prior mean. The programs can fix a
probability at 0 or 1 only; other values are refused. (Dynare's preprocessor accepts only values below 1, so an absorbing regime is written with zeros:
`[[3,1,0],[3,2,0]]`.) For a free matrix without any restriction put this line after `markov_switching`:

```
options_.ms.ms_chain(1).restrictions = {};
```

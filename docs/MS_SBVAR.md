# Markov-switching SBVARs (`ms_estimation`, `ms_irf`, ... and `sbvar`)

JDyn's port of Dynare 7.2's `matlab/ms-sbvar` toolbox (from pydyn's `pydyn/ms_sbvar`): the files `JDynCore/src/ms_sbvar*.jl`.

## The C programs

The `ms_*` commands run Dynare's own C programs (Daniel Waggoner and Tao Zha, GPL-3.0-or-later), each as a process of its own. They have
to be built once:

```
JDynCore/deps/msbvar/build.sh /path/to/dynare-7.2
```

It needs gcc and g++ (C++20), BLAS and LAPACK and the Boost headers (Debian, Ubuntu: `libboost-dev libblas-dev liblapack-dev`); 20 seconds.
JDyn looks for the programs in the folder named by `JDYN_MSBVAR_DIR`, then in `deps/msbvar`. There are no prebuilt ones yet. Without them
the `ms_*` commands stop with a message that says this; `sbvar` and `svar_global_identification_check` work without them.

The sources are compiled as they are, with Dynare's flags, but for one line: the vector of the filtered probabilities is one element too
short, which stops Octave with a segmentation fault for every other sample length. `host.cc` and `stub/modify_for_mex.h` stand in for the
MEX gateway.

## Use

```
var Y Pie R;
varobs Y Pie R;                               // the same variables in the same order, see below
svar_identification; lower_cholesky; end;
markov_switching(chain=1, number_of_regimes=2, duration=2.5);
svar(variances, chain=1);
set_dynare_seed(5);                           // needed for results that can be repeated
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

The random numbers of the C programs are the C++ library's `std::mt19937`, seeded with `options_.DynareRandomStreams.seed`. `sbvar` and the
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

## Places where Dynare 7.2 looks wrong

No ruling has been given on these: **JDyn does as Dynare in both modes.** (pydyn's list, with its proposals in its docs/MS_SBVAR.md.)

| No. | Dynare 7.2 | Evidence |
|---|---|---|
| 1 | the exclusions and restrictions of `svar_identification` count the variables in the order of the `var` statement, the data are in the order of `varobs`: with different orders the wrong coefficients are set to zero | Dynare's own `test_exclusions.mod` (`var R Pie Y; varobs Y Pie R;`), "equation 1, Pie, Y": the estimate leaves out Pie and R and keeps Y |
| 2 | the same in all figures of `ms_irf`, `ms_forecast`, `ms_variance_decomposition` | the same numbers are "R shock from R" with `var R Pie Y` and "Y shock from Y" with `var Y Pie R` |
| 3 | `markov_switching(restrictions=)` never reaches the programs; with three regimes or more they always get "only to a neighbouring regime, up and down equally likely", which nothing documents | the file `<tag>_markov_file.dat` is the same with and without the option |
| 4 | `ms_compute_mdd` reads its result with a pattern that knows no minus sign: `oo_.ms.mueller_log_mdd = -1` | data times 100: the file says -7.16e+02, `oo_` says -1 |
| 5 | every command replaces `oo_.ms` by the four matrices, so the log densities are gone after the next command (and `maxparams` always) | the reference results of `test_ms_variances` have no density although it runs `ms_compute_mdd` |
| 6 | `ms_compute_mdd(use_mean_center)` passes `-use_mean`; the program knows `-mean` | same result with and without |
| 7 | `ms_compute_mdd(output_file_tag=)`: the program writes under the simulation tag, overwriting that run's file, and `oo_` gets nothing | `mdd_t3_<file_tag>.out` instead of `mdd_t3_<output_file_tag>.out` |
| 8 | `ms_irf`, `ms_forecast`, `ms_variance_decomposition` with `simulation_file_tag=` read the draws of `file_tag` | same responses for two different files of draws |
| 9 | `ms_forecast(data_obs_nbr=)`: the program writes the data rows too, the m-file cuts the percentiles without them: `forecast.mat` and the figure mix them | horizon 3, 2 data rows: row 1 of "percentile 2" is row 4 of percentile 1 |
| 10 | without `set_dynare_seed` the seed is 0, and 0 means "seed at random" in the C programs: no two runs agree, unlike everything else in Dynare | two runs of the same file: `est_free` 1920.203 and 1920.204, other draws |
| 11 | `ms_irf ... Y;` stops: `'var_list' undefined` | the message |
| 12 | `svar_global_identification_check` stops after `upper_cholesky` or `lower_cholesky` | `matrix cannot be indexed with {` |
| 13 | `ms_variance_decomposition(no_error_bands)` has eight colours and stops with nine variables | `colors(9,_): out of bound 8` |
| 14 | with `regimes`, the forecast and variance figures of all regimes have one file name; only the last stays | six saves of `MS-forecast-1.eps` |
| 15 | `sbvar(indxgforehat=0)` (documented as `indxgforhat`, which is a syntax error) is stored as `ms.indxgforehat`; the m-files read `ms.indxgforhat` | the figure is drawn |
| 16 | the `.tex` files have `\end{figure}` without `\begin{figure}` | the files |

# Global sensitivity analysis (`sensitivity`, `irf_calibration`, `moment_calibration`)

A port of Dynare 7.2's toolbox `matlab/+gsa` and of `endogenous_prior_restrictions.m`, by way of pydyn (`JDynCore/src/gsa*.jl`).

| Part | What runs | File |
|---|---|---|
| Samples | Sobol points (scrambled with `ilptau=2` or more than 30 parameters), Latin hypercube (`ilptau=0`), Morris trajectories; uniform on the prior range or drawn from the priors; around a mode (`pprior=0`, `mode_file`), in a neighbourhood (`neighborhood_width`), or an MCMC sample (`ppost=1`) | `gsa.jl`, `gsa_run.jl` |
| Stability mapping | `stab`, `load_stab`, `pvalue_ks`, `pvalue_corr`, `alpha2_stab` | `gsa_run.jl` |
| Reduced-form mapping | `redform` with `threshold_redform`, `ksstat_redform`, `alpha2_redform`; Morris screening with `morris=1` | `gsa_mapping.jl` |
| Identification | `identification=1` with `morris=1` (screening) or `morris=2` (local identification at the draws, order 1) | `gsa_mapping.jl`, `identification.jl` |
| Fit of the observed series | `rmse`, `lik_only`, `load_rmse`, `var_rmse`, `pfilt_rmse`, `istart_rmse`, `alpha_rmse`, `alpha2_rmse`, and the data and filter options | `gsa_rmse.jl` |
| Calibration blocks | `irf_calibration`, `moment_calibration`: in the sensitivity analysis, in the likelihood (info 49) and in the `prior` command | `gsa_restrictions.jl` |
| GLUE file | `options_gsa.glue = 1`, only from MATLAB lines | `gsa_rmse.jl` |

## Use

The commands of a .mod file run as they stand:

```julia
using JDyn
dynare("model.mod")     # files and figures in model/gsa (model/gsa/screen with morris=1)
```

`gsa.run(M_, oo_, options_, bayestopt_, estim_params_, options_gsa)` and `gsa.smirnov_test(x, y, alpha, tail)` work in MATLAB lines.
As in Dynare the toolbox changes nothing in `oo_`, `M_` and `options_`: its results are the `.mat` files, the printed tables, the TeX
files (`options_.TeX`) and the figures, all with Dynare's names.  The built-in figure writer makes SVG; `graph_format` eps, pdf or fig
needs the Plots backend, as for JDyn's other commands.

The `sensitivity` command is not run by `JDyn.load`; the calibration blocks are read there.

## Accuracy

In Octave mode (what the acceptance runs use) the files under `gsa/` are compared with Dynare 7.2 run under Octave 8.4:

- Dynare's test files `gsa/ls2003a`, `cod_ML_morris` and `morris/nk_est`: identical.  (`prior simulate` draws from Octave's unseeded
  gamma and beta generators, so its draws and shares differ between any two runs, also of Dynare.)
- The cases of `test/test_gsa.jl`: identical.

- The other cases of pydyn's `tests/data/gsa`: identical to pydyn's reference values; `g_trd` (observation trends) and `g_two` (two
  commands, the second with the univariate smoother) were also compared with real Dynare, every file identical.

Traced to their first differing operation and mended (code outside the toolbox):

| What differed | First differing operation |
|---|---|
| variance decomposition of the identification screening, correlated shocks (`g_ide`) | `chol(Sigma_e, 'lower')` reads the lower triangle, the upper one differs in the last bit (`moments.jl`, `get_lower_cholesky_covariance`) |
| `cod_ML_morris` identification: `dDYNAMIC` | derivatives by dual numbers instead of the preprocessor's expressions (`identification.jl`, `_id_params_derivs`) |
| condition numbers, multiple and pairwise correlations | singular values with vectors instead of `svd(X)` alone; `cosn`'s `X\y` and inner products (`identification.jl`) |
| simulated moment uncertainty (the identification strength) | sums, `y'*y`, the autocorrelation's scaling and `eig(cc)` in another order or library (`identification.jl`) |
| derivatives of the model moments (`si_dMOMENTS`), and `AHess` from them | the pruned state space's products and their order (`identification.jl`, `_id_pruned_first_order`) |
| `Mco`, `Pco`, identification strength, the singular vectors `S`, `V` | `inv`, `\`, `svd(X,0)` and column sums in another library or order (`identification.jl`; `reflapack.jl`, `osvd_full(; econ)`) |
| `nk_est` inefficiency factors (`InefficiencyFactorsPerBlock`) | `mean`, `std`, the products and cubes of `mcmc_ifac.m` (`mcmc_diagnostics.jl`) |

With these, the `gsa/` and `identification/` files of the four test models equal real Dynare's value for value. The one exception
among their `.mat` files is the prior simulation of `ls2003a` (`prior/…prior_draws…`), which Dynare draws from an unseeded
generator.

## Differences from Dynare

- Where Dynare gives `save` a name without extension (`<fname>_<type>_restrictions`, `..._threshold`), Octave writes no extension and
  MATLAB adds `.mat`.  JDyn does as Octave.
- `nograph` is obeyed everywhere.  Dynare draws the screening and identification figures of the toolbox in spite of it.
- The impulse responses at the draws that Dynare writes to `gsa/<type>/<fname>_IRF_DSGEs*.mat` when an estimation has left `bayesian_irf`
  on are not computed (a warning says so): no command reads these files.
- An estimation writes the draws that `sensitivity(ppost=1)` reads to `metropolis/` only if the .mod file has a `sensitivity` command.

## Refused, or without effect

| Option | What happens | Why |
|---|---|---|
| `redform=1` without `threshold_redform` | stops | the mapping needs the SS-ANOVA-R toolbox, which Dynare does not ship; Dynare stops too |
| `kalman_algo=5`, skewed shocks | refused (the options `skewed_kalman.*` alone have no effect, with a warning) | Dynare stops too: the skewed filter is not compatible with `filtered_vars`, which the command sets |
| estimated initial states (`estimated_params` with `init`) | refused | |
| `options_gsa.namendo_tex`, `namexo_tex`, `namlagendo_tex` | refused | the TeX names come from the model |

## Places where Dynare 7.2 looks wrong

JDyn corrects them by default, reproduces Dynare with `replicate_dynare_bugs=true`, and warns once per run.  Each has a section in the
README.

| Id | Dynare 7.2 |
|---|---|
| [`gsa-reduced-form-needs-tex`](../README.md#dynare-bug-gsa-reduced-form-needs-tex) | the reduced-form analyses stop unless `options_.TeX=1` |
| [`gsa-likelihood-only-stops`](../README.md#dynare-bug-gsa-likelihood-only-stops) | `rmse=1, lik_only=1` stops: `'r2_MC' undefined` |
| [`gsa-screening-prior-file`](../README.md#dynare-bug-gsa-screening-prior-file) | `morris=1` with `neighborhood_width` stops: the screening reads `_prior.mat`, the sample is in `_mc.mat` |
| [`gsa-screening-tex-names`](../README.md#dynare-bug-gsa-screening-tex-names) | TeX names of the screening figures belong to other parameters |
| [`gsa-fit-at-mode-mixes-series`](../README.md#dynare-bug-gsa-fit-at-mode-mixes-series) | `rmse_mode`, `rmse_pmean` and the R2 there are wrong with two or more series (a missing transpose) |
| [`gsa-single-series-first-parameter`](../README.md#dynare-bug-gsa-single-series-first-parameter) | with one series the trade-off figure shows the first parameter, not the significant ones |
| [`gsa-loglinear-r2-levels`](../README.md#dynare-bug-gsa-loglinear-r2-levels) | R2 with `loglinear` is too high: the logged series are centred with the steady state in levels |
| [`gsa-first-likelihood-data`](../README.md#dynare-bug-gsa-first-likelihood-data) | the posterior kernel at the draws uses the first data set of the run, also after a command with other data |

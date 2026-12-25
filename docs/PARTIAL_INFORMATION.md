# Partial information (`stoch_simul(partial_information)`)

The solution of a linear model when agents observe only some variables (Pearlman, Currie and Levine 1986). Ported from pydyn, which follows Dynare 7.2's folder
`matlab/partial_information`: `JDynCore/src/partial_info.jl` (numbers), `results_pinfo.jl` (command, files, figures).

## Use

```
varobs c n r;                                    // what agents observe, today's values included
stoch_simul(order=1, partial_information, irf=30, contemporaneous_correlation) pi y r;
```

Without `varobs` every endogenous variable is observed. From Julia:

```julia
ws = dynare("model.mod")
stoch_simul!(ws, ["pi", "y"]; partial_information=true, irf=20)      # again, with other options
ws.oo_.irfs.pi_eps_a
```

`[dr, info] = PCL_resol(M_, options_, oo_)` works in MATLAB lines. `osr(partial_information)` optimises under full information and reports the optimum under partial
information; `estimation(partial_information)` is an estimation under full information without the classical smoother. Both are what Dynare does, and JDyn says so in a
warning. After `ramsey_model` the command works as for any model.

Results: `oo_.dr.PI_*` (`PI_ghx`, `PI_ghu`, `PI_TT1`, `PI_TT2`, `PI_nmat`, `PI_CC`, `PI_gev`, `PI_eu`, `PI_FL_RANK`), `oo_.dr.ghx`, `ghu`, `eigval`, `rank`, `ys`; `oo_.irfs`;
`oo_.autocorr`; `oo_.contemporaneous_correlation`. Dynare stores no `oo_.mean` and `oo_.var` here: the covariance matrix of all variables is in
`<fname>/Output/<fname>_PCL_moments` (`COV_YR0`, `COR_Y`, `AutoCOR_YRk`). The responses of all variables and of the state are in `<fname>_PCL_PtInfoIRFs_<k>_<shock>` next to the
.mod file. Both are MAT-files without extension.

`oo_.dr` has no `order_var` and is not written in Dynare's usual state, so commands that read it (`forecast`, `evaluate_planner_objective`, hence `ramsey_policy`) stop
afterwards in Dynare.

## Options

| Option | |
|---|---|
| `irf`, `irf_shocks`, `relative_irf`, `ar`, `contemporaneous_correlation`, `nomoments`, `nocorr`, `loglinear`, `nograph`, `irf_plot_threshold`, `graph_format`, `options_.lyapunov_*` | honoured |
| `order` | the solution is of order 1; a higher order gives Dynare's warning |
| `periods`, `simul_replic`, `hp_filter`, `one_sided_hp_filter`, `bandpass_filter`, `conditional_variance_decomposition`, `pruning`, `k_order_solver`, `dr` | Dynare accepts them and does nothing with them here; JDyn too, with a warning |
| `aim_solver`, `EXPECTATION(0)` | Dynare's error |
| `spectral_density`, `varexo_det`, `discretionary_policy` | refused; Dynare stops with an error of the interpreter |
| `TeX` | as for every `stoch_simul` of JDyn: no LaTeX tables |

## Measurement error

Agents see the variables in `varobs` exactly, unless the model declares measurement errors (`var y; stderr ..;` in `shocks`) or you set

```
options_.partial_information_measurement_error = 1e-6;            // variance; a line before stoch_simul (JDyn's and pydyn's own option, default none)
```

(from Julia: `stoch_simul!(ws, [...]; partial_information=true, partial_information_measurement_error=1e-6)`). A scalar, or one number for each name of `varobs`; it goes to the observed variables that
declare no error of their own. Negative or non-finite values are errors. Dynare always adds 1e-6 when the model has no measurement error; JDyn adds nothing and warns once
([why](../README.md#dynare-bug-pinfo-added-measurement-error)).

## How the default filter works

Variances are measured in units of the largest variance of a shock. The covariance `S` of the innovations of the observed variables may be singular: it is inverted on its informative
part only (a row whose innovation is below 1e-10 of the size of the terms it is made of is left out, then eigenvalues of the correlation matrix below 1e-13; rounding errors give about
1e-15, so two observed variables that differ by less than about 3e-7 of their size count as one). The Riccati equation is iterated, in Joseph's form, until it moves by rounding errors only.
Where it does not converge (a unit root that the observed variables do not reveal, say) the run stops. Where every observed variable has a measurement error, and the innovation
covariance is well enough conditioned, the doubling algorithm is used instead; otherwise error variances (and covariances) below 1e-10 of the largest shock variance count as zero, and a
warning names the variable. With `replicate_dynare_bugs=true` Dynare's doubling algorithm is used.

## Accuracy

In Octave mode the solution, moments and responses of the 30 reference models (`test/ref_pinfo`) equal Octave's bit for bit. The default mode agrees with them to rounding, except
where a correction listed below changes the result.

## Places where Dynare 7.2 looks wrong

Corrected by default, with a warning once per run; `replicate_dynare_bugs=true` does as Dynare. Each has a section in the README.

| Id | |
|---|---|
| `pinfo-added-measurement-error` | 1e-6 added to every variable |
| `pinfo-singular-block` | division by a singular matrix |
| `pinfo-responses-correlated-shocks` | impulse with correlated shocks |
| `pinfo-loglinear` | `loglinear` leaves levels |
| `pinfo-measurement-error-rows` | measurement errors in the wrong places |
| `pinfo-responses-no-measurement-error` | responses ignore them |
| `pinfo-unit-root-moments` | finite variances of unit roots |
| `pinfo-explosive-info` | info 4 for info 3 |
| `pinfo-steady-state-parameters` | `M_.params` not updated |
| `pinfo-varobs-row` | only the first observed name |
| `pinfo-near-singular` | Dynare stops: badly conditioned matrix |
| `pinfo-noprint` | Dynare stops: `noprint` |
| `pinfo-nocorr` | Dynare stops: `nocorr` |

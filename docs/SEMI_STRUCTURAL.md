# Semi-structural tools

Equation-by-equation work on a model: estimate its equations, evaluate them on data, show what drives them, and take some of them into another
model.  A port of Dynare 7.2's `matlab/ols`, `olsgibbs.m`, `surgibbs.m`, `cherrypick.m`, `aggregate.m`, `plot_contributions.m` and
`matlab/+equation` by way of pydyn (`JDynCore/src/semi_*.jl`).  Dynare's manual does not document these functions; the headers of its m-files do.

| Function | What it does | Results |
|---|---|---|
| `dyn_ols` | ordinary least squares, one equation at a time | `oo_.ols.<equation>`, `M_.params` |
| `sur` | seemingly unrelated regressions, iterated or not | `oo_.sur.<name>`, `M_.params`, `M_.Sigma_e` |
| `pooled_ols`, `pooled_fgls` | the same equations for several countries, with common parameters | `oo_.pooled_ols.<name>`, `oo_.pooled_fgls.<name>`, `M_.params`, `M_.Sigma_e` |
| `olsgibbs`, `surgibbs` | Bayesian estimation by Gibbs sampling: one equation, a system | `oo_.olsgibbs.<name>`, `oo_.surgibbs.<name>`, `M_.params` (posterior means) |
| `cherrypick`, `aggregate` | write some equations to `.inc` files; make a `.mod` file of such folders | the files |
| `equation.evaluate` | the right-hand side of equations on data | the data, with the left-hand variables |
| `plot_contributions` | what each variable contributes to an equation, between two sets of paths | a figure |

The estimators also write `<fname>/model/<tool>/<name>-declare.inc` and `<name>-initialize.inc`.

## In a .mod file

The calls and their arguments are Dynare's, in MATLAB lines:

```
verbatim;
  ds = dseries('data.csv');
  ds = dyn_ols(ds, {}, {'eq1', 'eq2'});
  sur(ds, {'a'; 'b'}, {'eq1'; 'eq2'}, 'mymodel');
  plot_contributions eq1 ds1 ds0 ;
end;
```

Dynare needs the option `json=compute` in the first line of the file; JDyn does not.  The tools also work in a driver script (`run_matlab`).

## From Julia

The first argument is the workspace of a run; its `M_` and `oo_` are read and changed.  The names are not exported.

```julia
ws = dynare("model.mod")
ds = JDyn.dseries(data, "1995Q1", ["y", "x"])                       # or JDyn.dseries("data.csv")
out = JDyn.dyn_ols(ws, ds; eqtags=["eq1"])                            # the data with the fitted values
ws.oo_.ols.eq1.beta
JDyn.sur(ws, ds; eqtags=["eq1", "eq2"], model_name="m")
JDyn.surgibbs(ws, ds, ["a", "b"], [0.0, 0.0], [1.0 0; 0 1], 20000; discarddraws=5000, thin=7)
JDyn.equation_evaluate(ws, ds, "eq1"; first="2000Q1", last="2010Q4")
r = JDyn.plot_contributions(ws, "eq1", ds1, ds0)                      # r.contribution, r.names, r.figure
JDyn.cherrypick(ws, "model", "part", ["eq1"]); JDyn.aggregate(ws, "new.mod", ["part"])
```

## Accuracy

In Octave mode with `replicate_dynare_bugs=true` the results are bit-identical with Dynare 7.2 under Octave 8.4 on the cases of
`test/test_semistructural.jl` (estimators, samplers and their densities, `equation.evaluate`, the text of the files) and on Dynare's own
30 test files that run under Octave, final parameters, contributions and generated files included.
`olsgibbs` draws gamma numbers with Octave's `randg`, which Dynare does not seed: two runs of Dynare differ, and JDyn gives the same draws only when a
recording of them is replayed (`src/replay.jl`).  `surgibbs` uses `randn` alone.

The default mode uses other factorisations, does not build the large Kronecker products, and agrees to rounding.

## Differences and refusals

- `create_sur_report` is refused: it needs Dynare's reporting toolbox.  The numbers are in `oo_.sur`.
- `estimate.nls` (`matlab/+estimate`) is refused, as in pydyn.  It cannot be called under Octave either.  `pac.estimate.nls` works.
- `plot_contributions` makes a figure like JDyn's other commands: written to `<fname>/graphs` with `plots=true`, shown with `display`, none with `nograph`
  (Dynare draws it all the same).  A `title` or `print` line after it does not see it.
- `surgibbs` draws no histograms (nor does Dynare under Octave).
- `cherrypick` deletes its output folder first, as Dynare does; JDyn refuses when that is the model's folder or one above it.
- `equation.evaluate` refuses results that would be complex numbers.
- The third column of the fitted names takes `'exp'`, `'log'`, `@exp` and `@log`, from Julia also a function; other functions are refused.
- A parameter called `i`, `j`, `Inf` or `NaN` is a parameter.  Dynare takes such a name in an estimated equation for a number and stops or returns complex
  estimates, which JDyn does not reproduce in either mode.
- `JDyn.load` runs `dyn_ols`, `sur` and `pooled_*`, because they change the parameters, and writes no files; the samplers, `cherrypick` and `aggregate` need `dynare`.

## Places where Dynare 7.2 looks wrong

Corrected by default and reproduced with `replicate_dynare_bugs=true`; each warns once per run and has a section in the
[README](../README.md#dynare-72-bugs).

| Id | Dynare 7.2 |
|---|---|
| `surgibbs-wishart-scale` | `surgibbs` divides the residual covariance by the sample size twice: posterior standard deviations far too small |
| `sur-standard-errors` | the standard errors of `sur` are those of an unweighted regression |
| `sur-durbin-watson` | the Durbin-Watson statistic of `sur` takes the differences of the first equation only |
| `ols-term-sign-dropped` | a subtracted term without a parameter, such as `- diff(z)`, loses its sign |
| `contributions-parameter-names` | `plot_contributions` overwrites parameters called `b`, `e`, `i` or `j` |
| `surgibbs-tags-ignored` | `surgibbs` with a model name ignores the equation tags |
| `surgibbs-sigma-not-stored` | `surgibbs` computes `M_.Sigma_e` and does not store it |
| `dyn-ols-update-params` | `dyn_ols` changes the parameters even with `update_params = false` |
| `gibbs-density-unsorted` | the posterior densities use a bandwidth computed on unsorted draws |
| `evaluate-lags-cut` | `equation.evaluate` gives NaN at the ends of the range although the data exist |
| `residual-removed-as-text` | `cherrypick` and `equation.evaluate` remove a residual also inside longer names |
| `aggregate-loses-tags` | `aggregate` drops an equation's other tags when its name holds a `:` |
| `ols-param-names-unchecked` | an unknown name in a list of `param_names` passes when another one is found |
| `surgibbs-five-arguments` | the documented call of `surgibbs` with five arguments stops |
| `pooled-ols-no-common` | `pooled_ols` without common parameters stops |
| `contributions-lead-message` | on an equation with a lead the error message itself fails |

Not a bug: `equation.evaluate` adds up `diff(x)` over the range, from the one value of `x` before it, but not `diff(log(x))`, which like
`diff(diff(x))` and `diff(diff(log(x)))` starts each period from the data.  On data that satisfy the equation the two agree.

Followed in both modes: in an equation a parameter is looked up by a part of its name when it stands inside the variable's side of a product (JDyn stops when
that is ambiguous); `pooled_ols` matches its patterns anywhere in a name, and its `varcovar.eq<i>` is the outer product of the residuals; `sur` adds the
stacked fitted values to the data as one long series; missing values inside the sample are not dropped; the `M_.Sigma_e` of `surgibbs` averages the
residuals of the draw before each kept one.

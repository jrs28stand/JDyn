# Identification analysis (`identification`)

`identification;` in a .mod file tells which parameters the model can pin down, before any data are used: from the moments of the observed variables, from
their spectrum, from the reduced form and from the minimal state space (Dynare's `matlab/+identification`). JDyn runs Dynare's files as they stand, at orders 1, 2 and 3.

```
varobs c n iv;
estimated_params; ... end;
identification(order=2, advanced=1, prior_mc=100);
```

## What is computed and where it is stored

Nothing is added to `oo_`. As in Dynare, the results go to `<fname>/identification/<fname>_identif.mat` (and `<fname>_<parameter set>_identif.mat`, and one file per block
of draws with `prior_mc`): `ide_moments_point`, `ide_spectrum_point`, `ide_minimal_point`, `ide_reducedform_point`, `ide_dynamic_point` and `ide_hess_point`, each with
the Jacobian, its rank, the parameters that are not identified (`ind0`, `indno`) and the collinearities (`Mco`, `Pco`).

Figures are written with `dynare(file; plots=true)` into the same folder, unless `nograph` is given: identification strength (`_ident_strength_`), and with `advanced`
the sensitivity bars, collinearity patterns and singular vectors; with `prior_mc` the means over the sample, the condition numbers and the singular vectors. With
`options_.TeX` and `graph_format=eps` each figure has its LaTeX loader. Not drawn: the Monte Carlo filtering of the draws with the highest condition numbers
(`MC_HighestCondNumber*`), which belongs to the sensitivity toolbox.

## Orders 2 and 3

The moments and the spectrum are those of the pruned state space (Mutschler, 2015), the reduced form has the second- and third-order rules, and the minimal
system adds the means to the first-order criterion. The derivatives with respect to the parameters are exact (`analytic_derivation_mode=0`, the default): the
equations of each decision rule are differentiated once, with the derivatives of the model evaluated on dual numbers. `-1` differentiates the whole solution numerically and `-2` only
the steady state and the model's derivatives; `options_.dynatol.x` is the step, and `options_.analytic_derivation_mode` the default of the option, as in Dynare. The strength is computed from simulated moments (Dynare has no asymptotic information matrix above order 1).

From Julia:

```julia
using JDyn
m = JDyn.load("model.mod")
ys, p = JDyn.steady_state(m)
dr = JDyn.k_order(m; order=3, ys=ys, params=p, pruning=true)
D = JDyn.solution_derivatives(m, dr, m.Sigma_e, ys, p, 1:3, [1], []; order=3)      # parameters 1 to 3 and the standard deviation of shock 1
D[:dghxx]                                                                          # endo x states^2 x parameters (standard deviations first)
```

MATLAB lines may call `identification.get_perturbation_params_derivs` (all four modes, `d2flag` too), `pruned_SS.pruned_state_space_system` (with the derivatives),
`identification.legacy_dynamic_g1/g2/g3`, `identification.unfold_g3` and `[xparam1, estim_params_] = set_prior(estim_params_, M_, options_)`.

## Accuracy

Order 1 agrees with Dynare under Octave to 1e-8 or better; orders 2 and 3 to 2e-6 relative (`test/test_identification_order.jl`), the size of the rounding in these
Jacobians, not bit for bit, also in Octave mode: the derivatives are the same formulas summed in another order. The ranks are equal. The derivatives of the decision rules
agree with the true ones of Dynare's Brock-Mirman test to 1e-14 relative.

## Draws of a sensitivity command

`identification(gsa_sample_file=1)` runs the Monte Carlo analysis at the stable draws that an earlier `sensitivity` of the same file saved
(`gsa/<name>_prior.mat`; 2: `<name>_mc.mat`; or the name of a file in that folder).

## Where JDyn differs from Dynare 7.2

Corrected by default, reproduced with `replicate_dynare_bugs=true` (README, "Dynare 7.2 bugs"): `ident-autocovariance-derivative-lag`, `ident-ghuss-derivative-permutation`,
`ident-fourth-moments-last-shock`, `ident-spectrum-shock-parameters`, `ident-dynamic-rank-third-derivatives` and `pruned-order3-spectrum`, all at order 3 only.

The last one concerns the spectrum criterion at order 3: Dynare's spectrum does not integrate to the variance, because one innovation of the pruned state space, the product of the lagged
state and two shocks, does not have mean zero given the past. A parameter can be counted as not identified for that reason alone (`test/test_white_spectrum.jl` has a model where it is).

Refused: order above 3; `discretionary_policy` above order 1; `analytic_derivation_mode` 0 or 1 where the steady state file changes the parameters (use -2) or where the
model has `max`, `min`, `sign`, `round` or an external function (use -1); `load_ident_files`; estimated measurement errors (Dynare's own error).

## Settings that the strength of identification uses (30 December 2026)

The strength at order 1 comes from the asymptotic information matrix of the Kalman filter. It uses `lik_init`, `presample`, `Harvey_scale_factor`, `kalman_algo` (2: the univariate filter),
`kalman_tol`, `riccati_tol` and a `filter_initial_state` block, whether the statement gives them or an estimation or an `options_` line before it, as in Dynare. With `lik_init=3` or `diffuse_filter`
it comes from simulated moments. `diffuse_filter`, `fast_kalman_filter` and `heteroskedastic_filter` left over from an estimation are ignored with a message (Dynare stops). Options that
this run does not read are named in a message, with the reason. `prior_range=1` needs finite third and fourth prior parameters.

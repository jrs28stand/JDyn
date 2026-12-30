# Method of moments (`method_of_moments`): GMM, SMM and IRF matching

A port of Dynare 7.2's toolbox `matlab/+mom` (through pydyn's). Dynare's .mod files run as they stand; the command can also be called from Julia.

| Part | What runs | JDynCore/src |
|---|---|---|
| Command and options | `method_of_moments` with every option of the manual, `matched_moments`, `matched_irfs`, `matched_irfs_weights`; several commands in one file; `[oo_, options_mom_, M_] = mom.run(...)`, `mom.matched_irfs_blocks` and `mom.matched_moments_block` in MATLAB lines | `mom_run.jl` |
| GMM | theoretical moments at orders 1 to 3 (pruned state space), numerical or analytic standard errors (`analytic_standard_errors`), analytic Jacobian (`analytic_jacobian`) | `mom.jl`, `params_derivs_higher.jl` |
| SMM | any order, `simulation_multiple`, `burnin`, `seed`, `bounded_shock_support`, measurement errors, missing data, HP, one-sided HP and band-pass filter | `mom.jl`, `moments.jl` |
| IRF matching | frequentist and Bayesian; order 1, or simulated responses at higher order; `irf_matching_file`; `relative_irf` | `mom.jl` |
| Weighting | `identity_matrix`, `diagonal`, `optimal`, a .mat file; several stages; `weighting_matrix_scaling_factor`; `penalized_estimator` | `mom.jl` |
| Optimisers | those of `estimation`, `13` (`lsqnonlin` of Octave's optim package), lists with `additional_optimizer_steps`, `mode_file`, `mode_check` | `lsqnonlin_octave.jl` and the optimisers of `estimation` |
| Bayesian IRF matching | random walk, independent, tailored (TaRB) and slice samplers, `mh_posterior_mode_estimation`, `load_mh_file`, `load_results_after_load_mh`, diagnostics | the samplers of `estimation` |
| Output | `oo_.mom`, `options_mom_`, `<fname>/method_of_moments/<fname>_mom_results.mat`, the mode files, figures | `mom_run.jl` |

## Matching impulse responses

1. **Declare the variables in the units of the data** (percent, annualised points) and list them in `varobs`.
2. **Say what is matched**, one line per variable and shock. Values and weights may be numbers or expressions of the workspace in parentheses:

   ```
   matched_irfs;
   var y;      varexo eps_i;  periods 2:16; values (dat(2,1)); weights (wgt(2,1));
   var rl_ann; varexo eps_tp; periods 1:16; values (dat(1,8)); weights (wgt(1,8));
   end;
   ```

   `periods 1` is the period of the shock. The usual weight is one over the variance of the empirical response. Without `weights` every response counts the
   same, whatever its unit. `matched_irfs_weights` adds covariances between responses.
3. **Scale the shocks.** The model's response is to one standard deviation: set the standard deviation in `shocks` to the size of the shock in the data, or
   estimate it (`stderr eps_i, ...`). With `relative_irf` the responses are divided by the standard deviation and multiplied by 100.
4. **Estimate.** Without priors `method_of_moments(mom_method = irf_matching, mode_compute = 4)` minimises the weighted distance. With priors for all parameters the
   same command is Bayesian: the distance is the log likelihood of the responses (Christiano, Trabandt and Walentin, 2010), and `mh_replic > 0` runs the chains.

From Julia:

```julia
using JDyn
ws = dynare("model.mod")
print(mom_report(ws))                                   # everything Dynare prints
ws.oo_.mom.irf_matching_mode.parameters                 # the estimates, under Dynare's names
matched_irfs_table(ws)                                  # (endogenous, shock, period, data, model), one per matched number
method_of_moments!(ws; mom_method=:irf_matching, mode_compute=4, mh_replic=0)     # the command again, with other options
```

**Responses that the model does not give directly** (cumulated responses, sums of variables, another timing) come from an `irf_matching_file`, a MATLAB function
`[irfs, error] = name(irfs, M_, options_mom_, ys_)`, which JDyn interprets. A Julia function in its place is faster:

```julia
function cumulate(irfs, M)                              # irfs: horizon x endogenous variables x shocks
    y = copy(irfs)
    k = findfirst(==("dy"), M.endo_names)
    cumsum!(view(y, :, k, :), irfs[:, k, :]; dims=1)
    y                                                   # or (y, true) when the parameters are not acceptable
end
ws = dynare("model.mod"; functions=Dict("cumulate" => cumulate))      # irf_matching_file = cumulate in the .mod file
```

`M` has `endo_names`, `exo_names`, `param_names`, `params`, `Sigma_e` and the steady state `ys`.

Things to watch:

- **The printed comparison table has wrong row names in Dynare 7.2** as soon as there are two shocks or the variables are not in alphabetical order. JDyn names the
  rows correctly (`mom-irf-table-row-names`); the figures and `oo_.mom` are right in both.
- At `order > 1` the model's responses are simulated averages. Dynare draws new shocks at every evaluation, so its distance is noisy; JDyn draws them once
  (`mom-irf-new-shocks-each-evaluation`).
- Flat directions show up as `NaN` standard errors or as a warning about the Hessian. `mode_check` draws the objective around the optimum.

## GMM and SMM

```
matched_moments; c; n; c*c; c*n; c*c(-1); end;
method_of_moments(mom_method = GMM, datafile = 'data.mat', order = 2, weighting_matrix = ['DIAGONAL','OPTIMAL'],
                  mode_compute = 13, analytic_standard_errors);
```

First moments are matched on the raw data, second moments on the filtered or demeaned data. `oo_.mom.J_test` is Hansen's test. With `penalized_estimator`
and priors, GMM and SMM add a penalty (prior mean and standard deviation, a normal approximation).

## Accuracy

In Octave mode (`JDyn.set_octave_exact!(true)`, `replicate_dynare_bugs=true`) `oo_.mom` equals Dynare's under Octave 8.4 **bit for bit** on Dynare's test files, with these
exceptions:

| Files | Difference | Cause |
|---|---|---|
| `cet_imh`, `cet_tarb`, `cet_slice`, `cet_rwmh` | about 1e-15 relative in `posterior_density` only | the kernel density's FFT |
| analytic derivatives at order 3 | about 1e-13 relative in the standard errors | the same formulas summed in another order |
| `examples/estimation/rbc_irf_matching` | the slice sampler's chains | their starting points are draws of Octave's unseeded `randg`, of which there is no recording |

Above order 2 the solution comes from the k-order library, which adds in the order of its threads: two runs of Dynare itself differ in the last bits, and an SMM estimate can
magnify that. The default mode uses Julia's own linear algebra: it ends at the same optimum, except where an optimiser stops early on a flat objective, where the last digits
decide the place. Numerical standard errors are only as good as their step: the AFVRR files set `se_tolx = 1e-10`, with which the standard errors move visibly between any two
computations. Prefer the default step (1e-5) or `analytic_standard_errors`.

`options_.mom_standard_errors_method` (JDyn's and pydyn's own, a line before the statement; GMM and SMM, not in Octave mode):

- `'check'`, the default: Dynare's numbers, with a warning when `se_tolx` is so small that rounding error moves a standard error by more than 5 per cent. It costs 8
  evaluations of the moments, and does not see a step that is too large.
- `'adaptive'`: steps relative to each parameter, chosen from the numbers (8 evaluations a parameter), and linear algebra that loses fewer digits. `se_tolx` and
  `analytic_standard_errors` are then not used. It warns when the result still moves with the error of the derivatives. Against numbers with 50 digits the error is below 1e-5.
- `'off'`: Dynare's numbers, no check.

## Speed

Seconds for whole files in the default mode, the second run in one session, on a machine that was busy with other work (compare the two ports, not single digits).
Dynare: Octave 8.4, from the reference runs, on the same kind of machine.

| File | Octave 8.4 | pydyn | JDyn |
|---|---|---|---|
| `AnScho_GMM_estimParams2` | 17 | 1.0 | 0.6 |
| `AnScho_SMM_estimParams0` | 88 | 0.7 | 0.7 |
| `AFVRR_M0` | 9 to 15 | 0.8 | 1.3 |
| `RBC_MoM_Andreasen` | 18 | 3.7 | 2.8 |
| `RBC_MoM_GMM_gradient_optim` | 132 | 5.5 | 1.8 |
| `RBC_MoM_prefilter` | 180 | 3.3 | 2.5 |
| `RBC_MoM_SMM_ME` | 181 | 6.1 | 8.4 |
| `RBC_MoM_SMM_ME_filter` | 201 | 1.8 | 2.4 |
| `RBC_MoM_optimizer` (32 optimisations) | 255 | 32 | 22 |
| `cet_mle` | 35 | 8.1 | 18 |
| `cet_rwmh` | 80 | 9.8 | 13 |

In `cet_mle` two thirds of the time is the first-order solution and most of the rest the user's `irf_matching_file`, which is interpreted: a Julia function in its place saves
that part. The first command of a session also compiles what it uses; the stages of the command are compiled separately, so that GMM does not wait for the samplers.

## Where JDyn differs from Dynare 7.2

Corrected by default, reproduced with `replicate_dynare_bugs=true`; each warns once per run and has a section in the README ("Dynare 7.2 bugs"):

| Id | Dynare 7.2 |
|---|---|
| `mom-gmm-calibrated-measurement-error` | GMM leaves the calibrated measurement errors of the shocks block out of the model's moments |
| `mom-j-test-includes-penalty` | the J test includes the prior penalty (`penalized_estimator` with a last weighting matrix that is not the optimal one) |
| `mom-smm-variance-factor` | SMM's correction for simulation noise (1+1/tau) is missing from the standard errors, and the J test multiplies by it where the theory divides |
| `mom-bounded-support-measurement-errors` | `bounded_shock_support` does not limit the measurement errors of SMM from above |
| `mom-duplicate-irf-periods` | `matched_irfs` accepts a period given twice, and the later value silently replaces the earlier |
| `mom-irf-new-shocks-each-evaluation` | IRF matching above order 1 draws new shocks at every evaluation |
| `mom-irf-table-row-names` | the comparison table has its row names in another order than the numbers |
| `mom-jacobian-numerical-switch` | `analytic_jacobian` alone does not switch to numerical derivatives when the steady state file changes estimated parameters |
| `mom-prior-restriction-warning` | the warning that endogenous prior restrictions are ignored needs both kinds of restriction |
| `pruned-order3-autocovariances` | the theoretical autocovariances at order 3 leave out one term (the variances are right) |
| `mom-order-3-stops` | `order=3` or `k_order_solver` stops |
| `mom-analytic-standard-errors-stop` | `analytic_standard_errors` stops when the steady state file changes estimated parameters |
| `mom-analytic-se-steady-state-parameters` | `analytic_standard_errors` and `analytic_jacobian` take a parameter as fixed that the steady state sets from estimated ones: wrong standard errors without a message. JDyn takes the derivatives of the model numerically there |
| `mom-irf-file-other-folder` | an `irf_matching_file` in another folder stops the run after the estimation |
| `mom-prior-restrictions-file` | `<fname>_prior_restrictions.m` is not used, and under Octave its presence breaks the saving of the results |
| `mom-linear-higher-order-stops` | GMM and SMM at order 2 or 3 stop on a linear model; JDyn uses order 1 and says so |
| `mom-simplex-penalized` | `mode_compute=13` with `penalized_estimator` stops at a parameter vector where the model cannot be solved |

The LaTeX tables of the posterior mode and mean are not written, as in JDyn's `estimation`; the loader of the IRF figure is.

## Refused

| Option | Why |
|---|---|
| `mode_compute = 11` | the online filter needs a likelihood (Dynare's own error) |
| `mode_compute = 12`, `102` | need MATLAB's Global Optimization Toolbox; not available in Octave either |
| `mode_compute = 13` for IRF matching, measurement errors with GMM, product moments above 2 with GMM | Dynare's own errors |
| `varexo_det` above order 1 | not supported by the simulated and pruned moments |
| `optim = ('Hessian', 0)` or `2` with `mode_compute = 5` | the objective has no contributions by period |
| `importdata` of spreadsheets or of text with rows of different lengths | read the file with a helper function instead |

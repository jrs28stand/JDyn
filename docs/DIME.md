# The DIME sampler (`posterior_sampling_method='dime_mcmc'`)

DIME is the Differential-Independence Mixture Ensemble sampler of G. Boehl (2022), a port of Dynare 7.2's `matlab/estimation/smc/dime.m`
(`JDynCore/src/dime.jl`, through pydyn's port).

An ensemble of `nchain` chains moves together. Each chain takes a step made of the difference between two chains of the other half of the ensemble. With
probability `aimh_prob` it instead tries a draw from a Student distribution fitted to the ensemble's history. No mode search and no Hessian are needed,
so it can be used on posteriors with several modes. It needs many likelihood evaluations: `nchain × niter`.

## Use

```
estimation(..., posterior_sampling_method='dime_mcmc', posterior_sampler_options=('niter', 400, 'tune', 200));
```

| Option | Default | Meaning |
|---|---|---|
| `nchain` | 5 per estimated parameter | chains; at least 7 (see below) |
| `niter` | 1500 | iterations |
| `tune` | `ceil(50000/nchain)` | iterations kept from the end as the posterior sample (1 to `niter`) |
| `aimh_prob` | 0.1 | probability of the independent proposal |
| `sigma` | 1e-5 | size of the noise added to the difference step |
| `gamma` | `2.38/sqrt(2 npar)` | length of the difference step |
| `df_proposal_dist` | 10 | degrees of freedom of the independent proposal |
| `rho` | 0.999 | weight the past ensembles keep |

The same options can be set by lines `options_.posterior_sampler_options.dime.<name> = ...;`.

As in Dynare: `prior_trunc` is reset to 0, there is no mode search (a `mode_file` gives the starting values of the model's parameters only), `mh_replic` is set to 0,
so that the classical smoother and forecast at the posterior mean run too, and no marginal data density is computed. `oo_.posterior_mode` is the best point of all
iterations. `oo_.lprob` holds the log posteriors of the kept iterations (not with `nodiagnostic`). The files are `<dname>/dime/chains.mat`,
`<dname>/dime/particles-1-<niter>.mat` and `<dname>/Output/<fname>_mh_mode.mat`. The posterior analyses (`bayesian_irf`, `moments_varendo`, `smoother`,
`filtered_vars`, `forecast`, `posterior_function`) run on the kept draws. With `options_.smc_posterior_mode_estimation = true;` the run ends after the mode and
the standard deviations over all iterations.

From Julia:

```julia
est = Estimation(m; posterior_sampling_method="dime_mcmc", posterior_sampler_options="'niter',400,'tune',200")
r = sample_smc(est)                 # DIMEResult: chains (iterations x chains x parameters), lprobs, particles
X = JDyn.kept_draws(r)              # draws x parameters
```

`estimate(m; ...)` with the same options returns the kept draws as `mcmc`.

## Closeness to Dynare

In Octave mode the chains, the log posteriors and the starting ensemble have Dynare's bits under Octave 8.4 (`test/test_smc_samplers.jl`). The starting ensemble draws
from the priors. Octave does not seed its gamma generator, so with beta, gamma or inverse gamma priors two Dynare runs differ from each other; the test replays a recording.

## Dynare bugs corrected

Each run that reaches one warns once; `replicate_dynare_bugs=true` gives Dynare's results.

| Bug | What Dynare 7.2 does |
|---|---|
| [`dime-missing-jacobian`](../README.md#dynare-bug-dime-missing-jacobian) | The Jacobian of the parameter transformation is left out: the draws do not follow the posterior |
| [`dime-initial-log-posterior`](../README.md#dynare-bug-dime-initial-log-posterior) | The chains start with their log **likelihood** as the log posterior: the log prior is missing until a chain first moves |
| [`dime-tune-one-more`](../README.md#dynare-bug-dime-tune-one-more) | `tune+1` iterations are kept; with `tune = niter` the run stops with an index error. JDyn keeps exactly the last `tune` (at least 1) |
| [`dime-posterior-mean-divisor`](../README.md#dynare-bug-dime-posterior-mean-divisor) | `oo_.posterior.metropolis.mean` and `.Variance` are divided by the number of parameters, not of draws |
| [`dime-logpost-index`](../README.md#dynare-bug-dime-logpost-index) | A draw used by the posterior analyses gets the log posterior of another draw |

### The Jacobian

The chains move in transformed parameters `x`: `theta = lb + (ub-lb)/(1+exp(-x))` between two bounds, `theta = lb + exp(x)` above one. The density of `x` is the
posterior of `theta` times `|d theta/d x|`. Dynare leaves out the second factor, so that its draws follow the posterior divided by `(theta-lb)(ub-theta)` (or
`theta-lb`) for every such parameter: they are pulled to the bounds, and longer chains do not help. JDyn includes the factor in the acceptance ratio and in the
weight of the ensemble in the adaptive proposal. What is stored (`oo_.lprob`, `lprobs`, the mode) is the log posterior of `theta`, as before.

Checks of 29 December 2026 (`test/test_rulings_29dec_c.jl` repeats them with fewer draws):

- Targets with known moments: with Beta(2,3) and Gamma(3) as target the draws have their means and variances; without the factor they have those of Beta(1,2) and
  Gamma(2), as the formula says.
- Dynare's small test model with four parameters (beta, gamma, inverse gamma and normal priors) against 720000 draws of random-walk Metropolis-Hastings: JDyn
  (140000 draws, two seeds) is within 0.009 posterior standard deviations in every mean and within 1.5% in every standard deviation. Dynare's formula is off by
  0.51 standard deviations in the mean of `rho` (0.30 for `kappa`, 0.19 for the shock's standard deviation) and gives `rho` a 16% smaller standard deviation.
- With uniform priors and a posterior far from the bounds the two hardly differ.

The bounds of the transformation are the prior's support, widened by 0.01 where the density does not vanish at the bound (as `dime.m` does); a draw outside the
support has density zero.

With `nchain = 6`, which Dynare's own check allows, the run stops in `randi` ("require IMIN <= IMAX"). JDyn stops too, before the first evaluation.

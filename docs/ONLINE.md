# The online particle sampler (`posterior_sampling_method='online'`)

This is the filter of Liu and West (2001), ported from Dynare 7.2's `matlab/estimation/online/online_auxiliary_filter.m` (`JDynCore/src/online.jl`, through pydyn's port).

**Read the results with care.** The port is complete so that nothing of Dynare is missing. It is not a sampler we recommend.

## What it is

One cloud of particles carries states and parameters together. It goes through the sample once, one observation at a time. At each date it picks the particles that
predict the observation well, moves their parameters a little, and weighs them again. The cloud left at the end of the sample is reported as the posterior.

## Why the results need care

- **One pass.** The data are never revisited. There is no chain to run longer and no convergence test.
- **The particles die out.** Each resampling copies good particles and drops the others. With many parameters or many periods few distinct ancestors are left. The
  reported spread can then be far too small.
- **The parameter step is an approximation.** It keeps two moments, not the shape of the distribution. The result does not converge to the exact posterior as the sample grows.
- **The cloud can collapse.** Nothing opens a cloud again that has shrunk to a few points. JDyn warns, and stops in the worst case ("When the particles collapse" below).
- **Nothing measures the error.** There is no acceptance rate, no marginal data density and no posterior mode.
- **It is sensitive to the last digit.** Resampling turns a difference of 1e-16 into a different set of particles.

Before using a result, run it with more particles and see whether the answer moves. Compare with a Metropolis-Hastings or SMC run when the model allows it.

## Use

```
estimation(..., posterior_sampling_method='online', posterior_sampler_options=('particles', 5000));
```

| Option | Default | Meaning |
|---|---|---|
| `particles` | 5000 | particles |
| `liu_west_delta` | 0.99 | discount factor; closer to 1 moves the parameters less |
| `liu_west_max_resampling_tries` | 5000 | draws allowed to find a parameter vector at which the model solves |
| `second_resampling` | false | resample again after weighing |

Also honoured: `order` (1, 2, 3), `options_.particle.pruning`, `nonlinear_filter_initialization` (1, 2 and 3), `resampling_threshold` (only with `replicate_dynare_bugs`), `prior_trunc`, `prefilter` at order 1, and the
three extensions of `docs/NONLINEAR_FILTERS.md`. A `filter_initial_state` block sets the mean of the initial states (Dynare ignores it: bug `initial-state-block-ignored`). `filter_algorithm` is ignored, as in Dynare: the sampler has its own filter. There is no mode search and `mh_replic` is 0; a `mode_file`
gives the starting values. The classical smoother and forecast run at the posterior mean (order 1). The files are `<dname>/online/parameters_particles-<t>.mat` and
`parameters_particles_final.mat`; with figures on, the trajectories of the parameters are drawn.

Dynare sets its generators to the 'default' seed here, whatever `options_.DynareRandomStreams.seed` says. From Julia `sample_smc(est; seed=5)` gives another one:

```julia
est = Estimation(m; posterior_sampling_method="online", posterior_sampler_options="'particles',5000")
r = sample_smc(est)     # OnlineResult: particles, the trajectories mean, median, std, lower and upper, history, frozen_at
```

## Stops

| Case | Why |
|---|---|
| `bayesian_irf`, `moments_varendo`, `posterior_function`; `smoother` and `forecast` unless `sub_draws` equals the number of particles | Dynare has no branch for this sampler and stops ("'pdraws' undefined"). JDyn says so before the run |
| Missing observations | Dynare's filter does not handle them |
| `prefilter` at order 2 and above | Dynare stops too |

## Closeness to Dynare

In Octave mode the sampler uses Octave's random numbers. With uniform priors every draw is Dynare's (`test/test_smc_samplers.jl`; Octave 8.4).

- **Orders 1 and 2 (with or without pruning):** the particles have Dynare's bits.
- **Order 3, small test model:** the particles agree to better than 1e-12 relative; the third-order terms of the k-order library differ from Dynare's in the last bits.

## Dynare bugs corrected

Each run that reaches one warns once; `replicate_dynare_bugs=true` gives Dynare's results.

| Bug | What Dynare 7.2 does |
|---|---|
| [`online-student-weights`](../README.md#dynare-bug-online-student-weights) | The first-stage Student weights square the quadratic form a second time, with the density of one variable and the measurement errors alone as scale |
| [`online-resampling-threshold`](../README.md#dynare-bug-online-resampling-threshold) | The variance of the parameter step is frozen once the effective number of particles is below `threshold x periods` |
| [`online-pruning-states-stuck`](../README.md#dynare-bug-online-pruning-states-stuck) | At order 2 with pruning the pruned states are never moved forward |
| [`online-percentile-index`](../README.md#dynare-bug-online-percentile-index) | With `second_resampling` the run stops unless `particles` is a multiple of 40 |
| [`online-subplot-grid`](../README.md#dynare-bug-online-subplot-grid) | The figure of the trajectories stops the run for 3, 7, 8, 13, ... parameters, also with `nograph` |

In an AR(1) observed with noise (40 periods, the exact posterior by numerical integration) the root mean square error of the two posterior means over 4 runs of 3000
particles was 0.12 and 0.14 posterior standard deviations, and 0.80 and 0.64 with Dynare's weights. In a nonlinear model of the same size with pruning it was 0.60
and 0.23 with 2000 particles, and 1.50 and 0.94 with Dynare's pruned states that never move. The Monte Carlo error of this sampler remains large with few particles.

The run also stops when the last allowed resampling try succeeds. JDyn does the same.

## When the particles collapse

**The warning.** In every period JDyn computes the effective number of particles, 1/sum(w^2) with the normalised weights w before any resampling. The first time it is not
above the number of estimated parameters, the run warns, names the period and both numbers, and goes on. From then on the covariance matrix of the parameter step rests on
fewer points than it has dimensions, and the posterior reported at the end can be much too narrow. This happens easily: in JDyn's test case (4 parameters, a linear model) it
comes in the first periods with 40 particles and in the second or third period even with 5000. What helps: more particles
(`posterior_sampler_options=('particles', 20000)`), larger measurement errors where they are defensible, or another sampler (below). There is no warning with
`replicate_dynare_bugs=true`.

**The stop.** JDyn computes the variance of the parameter step from the particles in every period, as Liu and West do; `resampling_threshold` therefore only matters with
`replicate_dynare_bugs=true`. The price is that nothing keeps the cloud open. With very informative data (small measurement errors, many periods, sharply
identified parameters) a few particles can take all the weight in one period; the variance of the cloud then goes to zero and does not come back. The
run stops ("the particles have collapsed to (almost) one point") when the spread of a parameter is down to a millionth of what it was at the start. (pydyn stops
only when `chol` fails, and otherwise reports standard deviations of 1e-10 or less.) Before that point the standard deviations can already be far too small.
Dynare's own test `dsge_base_Liu_West.mod` (order 3, 100 particles) collapses and stops; it runs with `replicate_dynare_bugs=true`, where the variance is frozen. Signs: a standard deviation that drops suddenly in the figure of the trajectories, and results that change from one seed to another by more than
their standard deviations. `second_resampling` and few particles make it much more likely. More particles help. On such data use another sampler: random-walk
Metropolis-Hastings (the default), the slice sampler, TaRB or `hssmc` for a linear model; `mh` with a particle filter for a model at order 2 or above.

# Particle filter for models with a bound (first and second order)

Which filter to use for an estimation: `docs/OBC_WHICH_FILTER.md`.

## What it is

A particle filter for models with **one** occasionally binding constraint, solved with the news method at order 1 or 2
(`obc_filter = particle`; the port of pydyn's `obc_pf.py`). It estimates the likelihood without bias: apart from the model
solution itself, the only error is simulation noise, which more particles reduce. The ensemble filter
(`docs/OBC_ENKF.md`) is many times faster but biased near a bound, however many members it has.

Code: `JDynCore/src/obc_pf.jl`, `obc_ahead.jl` (series that begin late), `obc_sim_estimation.jl`. Tests: `test/test_obc_pf.jl`, `test/test_obc_ahead.jl`.

## How to use it

```julia
e = Estimation(m; data=data, obc_filter="particle", obc_method="news", obc_order=2, obc_pf_particles=1000,
               mode_compute=0, mh_replic=0)
log_likelihood(e, theta)            # posterior_mode(e; mode_compute=7), sample_posterior(e; ...)
r = obc_filter_result(e)            # r.filtered, r.ess, r.binding_share, r.failed_periods
```

```
options_.occbin.obc_filter = 'particle';
options_.occbin.obc_method = 'news';
options_.occbin.obc_order = 2;
options_.occbin.obc_pf_particles = 1000;
```

Keywords take precedence over `occbin=Dict(...)` entries, which take precedence over the file's lines.

| Option (`obc_pf_`) | Default | Meaning |
|---|---|---|
| `particles` | 1000 | See the accuracy below. |
| `filters` | 1 | Number of independent filters whose likelihoods are averaged; each has `particles` particles. See "A filter that loses the state". |
| `seed` | 0 | The same random draws are used at every parameter vector. |
| `defensive` | 0.05 | Share of shocks drawn from their own distribution. |
| `blind` | 0.05 | Share of particles kept without looking at the period's data. |
| `dof`, `scale` | 8, 1.1 | Tails and width of the proposal. |
| `iterations` | 10 | Largest number of Gauss-Newton steps per side of the bound. |
| `burnin` | 0 | Constrained periods simulated before the sample. |
| `max_failures` | 0.05 | Largest share of draws without a solution in one period before the point is rejected. |
| `threads` | 1 | JDyn only. The numbers do not depend on it. Start Julia with `-t`. |
| `guided_start` | on | The particles for the period before the sample are chosen with the first period's data in view (below). |
| `look_ahead` | on | The next value of a series that begins late or has a gap guides the particles. See "Series that begin late or have gaps". Needs `guided_start`. |
| `initial_scale` | 1 | Standard deviations of the starting distribution, relative to the unconditional one (0 to 1). A smaller value changes the model's assumption about the start, and so the likelihood; use it when many starting points have no solution. |

Missing data are `NaN`: only observed rows are used, and an empty period adds nothing to the likelihood.

`filter_initial_state`: the particles start around the state that the block sets (states that it does not name keep the mean that they have without it), with the spread of the unconditional
distribution. At order 2 the mean is the stated value itself, without the second-order adjustment. Not with `burnin`.

`heteroskedastic_filter`: each period's shocks have the variances that `heteroskedastic_shocks` sets, also in the search, the start and the look-ahead. The decision rules and the
distribution of the state before the sample keep the ordinary ones. Such runs use the filter's general code, which is several times slower than the fast one; the ensemble filter's
fast code takes the option.

**Refused, with an error:** more than one constraint, no measurement error on an observed series, cubature, order 3,
OccBin's own solver, `obc_linearisation`, estimated initial states, `lik_init` other than 1, and the smoother (use
`obc_filter='enkf'`). A `.mod` run that asks for a smoother therefore stops there.

**Check your own model:** run two or three seeds and look at `r.ess`. If the smallest value is a few per cent of the
particles, use more.

**Starting draws (30 December 2026).** The first-order states before the sample are the standard deviations times the symmetric root of their correlation matrix times standard normals. Before, it was
the symmetric root of the covariance matrix, so that the draws, and with them the numbers for a given seed, depended on the units of the states. Models with one state keep their numbers.

## A filter that loses the state

In a model with as many shocks as observables and little measurement error, the data almost fix a particle's shocks once its state is given. If the few particles
with a good state are lost by chance, every later shock is inferred from a wrong state, and the likelihood can end hundreds of log points too low. The effective sample
size stays healthy.

**The warning.** `r.shock_size` is the filtered mean of z'z / k for the k standardised shocks of each period: 1 on average if all is well. JDyn warns if its mean over
any 10 periods passes 3 (`JDyn.obc_pf_lost_from(r)` gives the first period of such a stretch). It cannot tell a lost state from parameters that fit very badly, and it misses mild cases.

**The remedy.** `obc_pf_filters = 4` runs four filters with different seeds and averages their likelihoods (not their logs). The mean is unbiased like each filter, and a
collapsed filter counts as nothing. A filter that ends without a likelihood counts as zero; the point is rejected only if all of them do. `r.filters` holds the log
likelihood of each. pydyn measured on a medium-scale model (34 variables, 5 shocks, 150 periods): 6 of 120 single filters collapsed, none of 30 averages of four, with less
noise than one filter of four times the size. The default stays one filter, because averaging multiplies the cost.

## How it works

Each period, for each particle:

1. **One search per side.** Gauss-Newton steps look for the shocks that explain the data with the bound binding this period,
   and again with it not binding. Each search stays on its side. Derivatives are analytic, with the solver's active set fixed.
2. **Weight of each side.** The linearised problem is a normal distribution cut off at the bound. Its mass estimates the
   probability of the period's data on that side.
3. **Choice of particles.** Last period's particles are resampled with these masses, so with a look at the current data.
4. **Draw.** Shocks come from a Student mixture over the two sides plus 5% prior draws.
5. **Weights** use the full mixture density and the true model solution. A poor proposal adds noise, not bias.

Draws without a solution get weight zero and are counted (`failed_members`). In the search, points that the fast solver
cannot settle are skipped without the complete regime search.

**Start of the sample (25 December 2026).** The unconditional distribution of persistent states is many times wider than one period's shocks. With
many observed series, hardly any draw from it is near the first period's data, and that period's likelihood came out far too low: by 25 log points
with 8,000 particles in a model with 21 states near a unit root and 12 observed series, almost independently of the number of particles, while all later
periods were right and `r.ess` showed nothing. The starting draws now come from the distribution given the first period's data (and a share `defensive` from the
unconditional one), with importance weights, so the estimate stays unbiased. This distribution is a mixture over how long the bound binds from the first period on:
0, 1, 2, ... periods, each a linear model, with less weight for lengths that are not the model's own answer. It works at orders 1 and 2, with periods without data
before the first observation, and is a port of pydyn's `obc_pf._guided_start` (equal to it given the same draws). With the model without the bound alone, a sample that
begins at the bound gave a standard deviation of 2.5 with 100 particles on the NKM example; the mixture gives 0.04. At order 2 the parameter recovery study measured
a spread of 4.3 before and 1.1 after on its medium model (1,000 particles, in pydyn).

- **Speed (29 December 2026):** lengths of a spell whose share is zero whatever the solution are no longer solved. With the bound far out of reach each of them needed the integer
  programme: about 40 s for one start of the four-series test model, now a few milliseconds. The numbers are the same.
- **Not with `burnin`:** starting periods with the bound keep the plain start. With many observed series and persistent states, do not trust the level of the
  likelihood there.
- **Series that begin later** than the others: see "Series that begin late or have gaps".
- **`initial_scale`** scales the whole start: 0 means that every particle starts at the steady state (order 2: at the mean).

**Choice of the proposal (25 December 2026).** The ancestor of a particle and the component of its proposal are drawn separately. Both used to come from
one evenly spaced sweep. When all particles have about the same weight, that sweep hits each of them at the same place, so all took the same component, and
in a share `defensive` of such periods every draw was made without looking at the data (two of eight runs of the model above were 17 to 32 log points off in
the first period).

**Start of the search (23 December 2026).** The search starts from the shocks that fit the data if there were no bound. If the
model has no solution there, it starts from a half, a quarter or none of those shocks. Before this fix it gave up, and all
particles of that period were drawn blind. On NKM (order 1, bound binding 21% of the time) this happened in one period at one
of seven parameter vectors: the likelihood varied over seeds with a standard deviation of 3.0 and was 5 log points too low on
average. With the fix: 0.35 (measured in pydyn). More particles, more steps, more blind draws or a wider proposal did not help. `unguided` in the
result is the weight of the particles for which the search found nothing; a warning is given if it passes one half.

**No integer programme in the search (23 December 2026).** Under `lcp` too, a search point that the active-set solver leaves open
now counts as unsolved. Before, each one went to the integer programme: on NKM with a frequently binding bound, one likelihood
with 500 particles took 25 to 68 s of processor time at one of the parameter vectors in pydyn, and now takes 4 s with the same
value. Only the proposal depends on this; the weights still use the complete solver.

At order 1 away from the bound, with a normal proposal, all weights are equal: this is the conditionally optimal filter.

## Series that begin late or have gaps (29 December 2026)

**What was wrong.** The start used the first period with data only. A series that begins later and says much about a persistent state found particles that nothing had
guided, and the likelihood was far too low in the period in which it begins. A series that is missing for many periods and returns has the same problem.

**What the filter does now.** While a series is missing, its next value already guides the particles (the port of pydyn's `obc_ahead.py`). For each period the filter computes the
density of that next value given the state variables, called psi, from the linear solution without the bound. It is used in three places: the starting particles are drawn
with the first values of the late series in view; the search for each period's shocks treats the later value as one more observation with a large error; the weights
are multiplied by psi of the new state and divided by psi of the old one. The factors cancel over the sample, so the likelihood estimate stays unbiased, however poor
psi is. This is a *twisted particle filter* (Guarniero, Johansen and Lee 2017, *JASA* 112, arXiv 1511.06286).

**Three protections**, because the linear solution is wrong at the bound:

- psi takes account of what the other series show until the value arrives. Without this it blames the wrong state.
- After a period without any data, psi covers only the series that were already missing before it or are still missing in the next period with data.
- 5% of psi does not depend on the state, so that no particle is ruled out by the linear forecast.

**Results** (measured with JDyn). pydyn's test model: 21 states with roots 0.985 and 0.99, 12 series, 60 periods, no bound in reach, exact value from the Kalman filter. Error of
the log likelihood, mean / standard deviation, 12 seeds with 500 particles and 6 with 2,000:

| | 500 particles: without | 500: with | 2,000: without | 2,000: with |
|---|---|---|---|---|
| 4 series begin in period 21 | -3.3 / 2.3 | -0.4 / 0.6 | -0.9 / 1.6 | -0.2 / 0.4 |
| 8 series begin in period 21 | -31.9 / 14.5 | -0.1 / 0.6 | -13.9 / 5.4 | -0.3 / 0.3 |
| 8 series missing in periods 21-40 | -7.6 / 4.7 | -0.4 / 0.7 | -4.7 / 4.2 | -0.3 / 0.6 |
| All series from the start (nothing changes) | -0.2 / 0.8 | -0.2 / 0.8 | | |

No single period's term is off by more than 0.3 (root mean square, 500 particles); without the look-ahead up to 30. pydyn has the same picture with its own data. Small models gain little.

**Time.** NKM, 120 periods, 1,000 particles, one thread, seconds without / with in an estimation: output begins in period 21, 0.67 / 0.68 (order 2: 1.04 / 1.05); output seen every
third period, 0.70 / 0.75 (1.18 / 1.25). `occbin_filter` adds the second run: 0.81 and 1.14 (1.37 and 1.85). With complete data nothing is added.

**Terms by period.** Inside such a stretch the particles know later data. The density of a single period and the filtered means must not, and they cannot be had by
reweighting. They come from a second run without psi through the stretch, from the same particles; the period in which the last missing value arrives gets the rest, so the
sum is the better estimate. `presample` and `r.lik` keep their meaning. `r.ess`, `r.shock_size`, `r.unguided` and `r.failed_periods` describe the run that gives the likelihood. A mode
search or a sampler needs the sum only, and the second run is left out unless `presample` ends inside a stretch: `obc_filter_result(e)` then holds `NaN` for the periods of
a stretch (`r.lumped` lists the stretches). Use `occbin_filter(e, theta)` for them.

**When nothing changes.** Without a late series or a gap the results are the same bit for bit. This also holds if all series miss the same periods, or if a series
ends early. `obc_pf_look_ahead = false` gives the earlier numbers in every case.

**Checks.** Given the same random numbers JDyn and pydyn agree on 39 cases (linear model, `nk` at the bound, NKM; orders 1 and 2, `lcp` and `regime`; late, gaps, empty periods, a burn-in,
a narrower start): psi's matrices to 2e-13 relative, log likelihoods and terms by period to 4e-12, filtered means to 5e-13. psi equals the conditional density computed from the joint normal law of all later data. The
mean likelihood ratio to the exact value is 1 within the test's 4 standard errors in 25 cases with 30 to 60 particles and 200 seeds, 12 of them at the bound (`test/test_obc_ahead.jl`).

**What it does not cover.** The ensemble filter does not look ahead. With `burnin` the start still ignores the data; psi only weights it. pydyn also tried looking ahead at all later
data in every period: better in a linear model, much worse where the bound starts to bind.

## Accuracy (measured with JDyn, December 2026)

**Exact reference.** `test/obc/ho/nk_occ.mod` has one state, so its likelihood is a sequence of one-dimensional integrals
(80 periods, measurement error 1% of variance, the bound binding in part of the sample). 1,000 particles, 20 seeds:

| | mean error | sd |
|---|---|---|
| order 1, complete / with gaps | 0.03 / 0.01 | 0.12 / 0.10 |
| order 2, complete / with gaps | 0.02 / 0.04 | 0.11 / 0.11 |

(The four rows share their seeds.) 200 further seeds at order 1: mean error -0.008 (standard error 0.007), mean likelihood
ratio to the exact value 0.998 (0.007). With 20 particles over four periods that enter the bound, 200 seeds, the likelihood
ratio averages 1 within 4 standard errors (the test's bound). The smallest effective sample size was above 830 of 1,000.

**Against pydyn.** Given the same random draws the two ports give the same numbers (`nk` and NKM, orders 1 and 2, `lcp` and
`regime`, with gaps: log likelihoods within 4e-8). With their own draws, 1,000 particles, 10 seeds (40 where marked):

| Log likelihood: mean (sd) | JDyn | pydyn |
|---|---|---|
| NKM order 1, `lcp` | 1632.56 (0.28) | 1632.45 (0.16) |
| NKM order 1, `regime` (40) | 1632.51 (0.29) | 1632.54 (0.25) |
| NKM order 2, `lcp` | 1633.24 (0.24) | 1633.22 (0.31) |
| bf order 1 (40) | 563.69 (0.14) | 563.74 (0.16) |

**Differences between parameter vectors** (theta and 1.02 theta, common draws, 10 seeds; mean and sd): NKM order 1 `lcp`
3.04 (0.36), `regime` 2.98 (0.24), order 2 3.33 (0.35); bf -3.86 (0.16). pydyn: 3.03 (0.18), 3.07 (0.21), 3.25 (0.19),
-3.83 (0.08). NKM and bf have no exact reference: this is agreement between two ports of one filter.

**From pydyn's study, not re-run with JDyn** (pydyn `docs/OBC_PARTICLE.md`): order 2, several data sets and measurement
errors of 1, 5 and 25% of variance: seed sd 0.10-0.30 on `nk` and 0.15-0.47 on NKM at 1,000 particles; on `nk` with a
"guided" particle filter at its old two search steps, errors were -5 to -29, on NKM that filter was as good for the same
time. JDyn has no guided particle filter. Small measurement error (0.01% of variance) and an observed policy rate that is
flat at the bound were also covered there.

## Speed

**30 December 2026.** A likelihood evaluation runs on the numbers it needs only (`JDynCore/src/obc_pf_lean.jl`; default mode; LCP, or regime formulation with conditions that are affine in the variables).
Method, draws and tolerances are those of `obc_pf.jl`, and the same draws give the same log likelihood to 1e-10. `filtered` is found by the general code when it is read, so reading it costs a second run.
Keyword `means = false` of `obc_particle_filter`; `JDyn.JDynCore._SF_LEAN[] = false` switches it off. Milliseconds of processor time per likelihood, one thread, on `bench/filters` (see `docs/OBC_ENKF.md`):

|  | before | now | pydyn |
|---|---|---|---|
| particle, order 1, `regime` | 459 | 156 | 399 |
| the same, look-ahead (two series with gaps) | 486 | 161 | 387 |
| particle, order 1, `lcp` | 405 | 168 | 376 |
| particle, order 2, `regime` | 915 | 503 | 750 |

The figures before that. Seconds per likelihood with 1,000 particles, one thread unless stated, same machine (2 cores); the NKM rows for JDyn on 24 December 2026, the others and pydyn's before the
performance round of those days:

| | periods | JDyn | JDyn, 2 threads | pydyn |
|---|---|---|---|---|
| NKM order 1, `lcp` | 120 | 1.0 | 1.2 | 3.8 |
| NKM order 1, `regime` | 120 | 1.3 | 1.4 | 8.1 |
| NKM order 2, `lcp` | 120 | 1.4 | 1.5 | 4.3 |
| NKM order 2, `regime` | 120 | 2.1 | 1.8 | 9.8 |
| bf order 1 | 100 | 4.2 | 3.3 | 6.5 |
| bf order 2 (a faster host) | 100 | 2.9 | 1.9 | 5.3 |
| `nk` order 1 / 2 / 2 `regime` (same faster host) | 80 | 0.52 / 0.62 / 2.5 | 0.58 / 0.66 / 1.4 | 1.1 / 1.2 / 3.0 |

**The cost depends on the parameter vector.** The table is at one vector per model. In a random-walk run on NKM (60 periods,
300 particles) most proposals took 0.25 s and some 1.5 to 3.4 s (where the data fit badly and the searches are longer); a
mode search and a 300-draw MCMC run there averaged 1.5 s per evaluation.

One evaluation still allocates about 1 GB of working matrices (2 GB with `regime`): the garbage collector's share depends on
what else the session holds.

## Not established

- Models with many more states or shocks (tested: at most 7 states and 3 shocks), and spells much longer than these.
- Parameter recovery and long MCMC chains beyond one model: pydyn's `docs/OBC_RECOVERY.md` tests recovery on NKM (4 parameters,
  10 simulated data sets per design) and runs one chain of 4,000 draws. The likelihood is noisy but fixed for a given seed, so it has small jumps in the
  parameters: use a sampler or a derivative-free optimiser.
- Whether a smoother built on these particles would work.

# Particle filter for models with a bound (first and second order)

## What it is

A particle filter for models with **one** occasionally binding constraint, solved with the news method at order 1 or 2
(`obc_filter = particle`; the port of pydyn's `obc_pf.py`). It estimates the likelihood without bias: apart from the model
solution itself, the only error is simulation noise, which more particles reduce. The ensemble filter
(`docs/OBC_ENKF.md`) is many times faster but biased near a bound, however many members it has.

Code: `JDynCore/src/obc_pf.jl`, `obc_sim_estimation.jl`. Tests: `test/test_obc_pf.jl`.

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
| `seed` | 0 | The same random draws are used at every parameter vector. |
| `defensive` | 0.05 | Share of shocks drawn from their own distribution. |
| `blind` | 0.05 | Share of particles kept without looking at the period's data. |
| `dof`, `scale` | 8, 1.1 | Tails and width of the proposal. |
| `iterations` | 10 | Largest number of Gauss-Newton steps per side of the bound. |
| `burnin` | 0 | Constrained periods simulated before the sample. |
| `max_failures` | 0.05 | Largest share of draws without a solution in one period before the point is rejected. |
| `threads` | 1 | JDyn only. The numbers do not depend on it. Start Julia with `-t`. |
| `guided_start` | on | The particles for the period before the sample are chosen with the first period's data in view (below). |
| `initial_scale` | 1 | Standard deviations of the starting distribution, relative to the unconditional one (0 to 1). A smaller value changes the model's assumption about the start, and so the likelihood; use it when many starting points have no solution. |

Missing data are `NaN`: only observed rows are used, and an empty period adds nothing to the likelihood.

**Refused, with an error:** more than one constraint, no measurement error on an observed series, cubature, order 3,
OccBin's own solver, `obc_linearisation`, estimated initial states, `lik_init` other than 1, and the smoother (use
`obc_filter='enkf'`). A `.mod` run that asks for a smoother therefore stops there.

**Check your own model:** run two or three seeds and look at `r.ess`. If the smallest value is a few per cent of the
particles, use more.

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

- **Not with `burnin`:** starting periods with the bound keep the plain start. With many observed series and persistent states, do not trust the level of the
  likelihood there.
- **Still open:** a single series that begins later than the others can have too low a likelihood in its first period with data.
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

Seconds per likelihood with 1,000 particles, one thread unless stated, same machine (2 cores); the NKM rows for JDyn on 24 December 2026, the others and pydyn's before the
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

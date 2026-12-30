# Nonlinear filters (estimation at order 2 and above)

`estimation(order=2, filter_algorithm=...)` (and order 3): what each filter does in JDyn, which one to use, missing observations,
mixed frequencies, the differences from pydyn and the evidence. Code: `JDynCore/src/nonlinear_filters_corrected.jl` (the default
filters and the dispatch), `JDynCore/src/nonlinear_filters.jl` (Dynare 7.2's versions, run with `replicate_dynare_bugs=true`).
Tests: `test/test_nonlinear_corrected.jl` (references written independently of the filters, and pydyn's likelihoods),
`test/test_nonlinear_estimation.jl` (Dynare 7.2 reproduced).

**Where the numbers come from.** JDyn's corrected filters are a port of pydyn's and give the same likelihoods to rounding (see
"Agreement with pydyn"). The accuracy study below (tables of errors by filter and curvature, sigma-point variances, long gaps) was
run with pydyn on 22 December 2026 and was not repeated in Julia; timings are JDyn's own where they say so.

## Which filter to use

| Situation | Use | Why |
|---|---|---|
| Mild curvature, many evaluations (mode finding, first look) | `nlkf` | about 0.02 s per likelihood; no random numbers |
| Any curvature, moderate cost | `gf` with `distribution_approximation=montecarlo` | within 1.1 log points of the reference in every case measured (differences between parameter vectors: 1.6) |
| Final results, strong curvature, checks of the two above | `sis` or `apf`, 20,000 particles or more | consistent: the error vanishes with the number of particles |
| Small measurement errors (10% of the standard deviation or less) | `apf`, or `cpf` with `cpf_weights=murrayjonesparslow` | `sis` needs very many particles |
| Long runs of empty periods (several months or more) | `sis`, `apf` | the Gaussian filters lose variance, see below |
| `gf` or `gmf` with their default sigma points | only if the model is almost linear | the filtered covariance collapses, see below |

Errors in log points against the reference particle filter (100,000 particles, 4 runs; its standard error is 0.1 to 0.5). Models with 2, 5 and
4 states, 2, 3 and 2 shocks, 2, 3 and 2 observables; 60 periods; measurement errors 30% of the standard deviation. "Curvature": size of the
quadratic terms relative to the linear ones for movements of one standard deviation. First number: largest absolute error of the
log likelihood over the three models. Second: largest absolute error in the DIFFERENCE between a base parameter vector and three others
(shocks +12%, persistence x0.96, curvature x1.4), which is what estimation uses. The simulation filters' figures are averages of 3 runs and contain
their Monte Carlo noise. "Gaps": 25% of the values missing at random, 13 empty periods (12 in a row), one series starting late.

| Filter | 0.03 complete | 0.03 gaps | 0.1 complete | 0.1 gaps | 0.3 complete | 0.3 gaps |
|---|---|---|---|---|---|---|
| Kalman filter on the linear part | 0.3 / 0.2 | 0.8 / 0.5 | 7.2 / 1.1 | 1.6 / 2.2 | 89 / 9.9 | 46 / 6.3 |
| `nlkf` (unscented) | 0.3 / 0.2 | 0.5 / 0.2 | 1.0 / 0.9 | 0.9 / 0.7 | 8.5 / 8.7 | 3.2 / 4.4 |
| `gf`, `distribution_approximation=montecarlo`, 20,000 draws | 0.2 / 0.2 | 0.2 / 0.1 | 0.3 / 0.2 | 0.6 / 0.3 | 0.2 / 1.6 | 1.0 / 0.7 |
| `gf`, default sigma points | 0.5 / 0.6 | 0.2 / 0.3 | 4.1 / 3.7 | 2.7 / 1.6 | 74 / NaN | 25 / 7.7 |
| `sis`, 20,000 | 0.1 / 0.5 | 0.3 / 0.4 | 0.6 / 0.8 | 0.3 / 0.9 | 1.5 / 1.5 | 0.4 / 0.6 |
| `apf`, 20,000 | 0.6 / 0.6 | 0.1 / 0.3 | 0.2 / 0.3 | 0.2 / 0.3 | 1.7 / 2.1 | 0.4 / 0.6 |
| `cpf`, `amisanotristani` (default), 2,000 | 1.4 / 1.6 | 0.4 / 0.8 | 1.8 / 1.6 | 1.4 / 0.6 | 5.2 / 1.8 | 1.4 / 0.9 |
| `cpf`, `murrayjonesparslow`, 2,000 | 1.1 / 1.6 | 0.6 / 0.9 | 0.7 / 1.7 | 0.6 / 1.3 | 1.8 / 1.8 | 0.8 / 1.1 |
| Dynare 7.2 `gf` | 152 / 43 | refused | 144 / 20.0 | refused | 112 / 19.5 | refused |
| Dynare 7.2 `nlkf` | 33 / 2.7 | refused | 33 / 5.4 | refused | 69 / 12.6 | refused |

Cost per likelihood in milliseconds, one core, 5 states, 3 shocks, 3 observables, 100 periods, the same data and the same
(Octave) random numbers in both ports, measured 22 December 2026 (the likelihoods agree to the 8 decimals printed):

| Filter | JDyn complete / gaps | pydyn complete / gaps |
|---|---|---|
| `nlkf` | 1.4 / 1.1 | 14 / 13 |
| `gf`, sigma points | 2.9 / 2.6 | 34 / 31 |
| `gmf`, sigma points | 15 / 13 | 169 / 150 |
| `gf`, 5,000 draws | 180 / 172 | 2,800 / 2,790 |
| `sis`, 5,000 particles | 83 / 80 | 1,100 / 1,090 |
| `apf`, 5,000 | 175 / 154 | 1,260 / 1,220 |
| `cpf`, 1,000 | 148 / 120 | 500 / 410 |

The pydyn column is in Octave-random-number mode; the single timings vary by about 20% between runs.

## Known limits

**`gf` and `gmf` with sigma points (their default) collapse.** The filters importance-sample with 2(n+q)+1 nodes. In a linear model all the
weights are equal and the result is exact. In a curved one the weight can fall on one node, the filtered covariance goes to zero, and
the next likelihoods are far off. JDyn (as pydyn) warns (once per session) when one node has more than 95% of the weight in some period, but
the likelihood can be poor without it. The default was not changed, because it is Dynare's; the recommendation is
`distribution_approximation=montecarlo`. The draft merge request !2672 has the same algorithm and the same numbers: its own code, run in Octave on
four curved models, gives errors of -0.4, -9.6, -38.7 and -74.6 for `gf` where `nlkf` gives -0.7, -5.3, -6.4 and -8.6.

**`nlkf` uses a normal density.** It ignores the skewness of the observables, so its error in one sample is proportional to the curvature, with
either sign. Over 12 data sets with 3 states and curvature 0.05 the mean error was -0.44 (standard error 0.24) complete and -0.21 (0.12) with gaps; the Monte Carlo
`gf` had -0.03 (0.08) and -0.02 (0.03).

**Sigma points get the variance of quadratic terms wrong (a property of the rules, not a Dynare bug).** With 2n+1 or 2n nodes the mean of a
quadratic function of a normal vector is exact, but its variance is not. Share of the true variance of the quadratic part captured in one step
(average over the variables and 20 random models; range over models):

| States + shocks | unscented (default) | cubature |
|---|---|---|
| 2 + 2 | 0.92 [0.54, 1.40] | 0.42 [0.18, 0.82] |
| 4 + 2 | 1.02 [0.48, 1.37] | 0.63 [0.27, 0.91] |
| 6 + 3 | 1.01 [0.62, 1.36] | 0.72 [0.43, 1.07] |
| 10 + 4 | 1.06 [0.84, 1.41] | 0.84 [0.61, 1.10] |
| 20 + 7 | 1.07 [0.96, 1.31] | 0.95 [0.85, 1.16] |

Effect on `nlkf`'s log likelihood (80 periods), exact closed-form moments / unscented / cubature:

| States, shocks, observables | curvature 0.1 | curvature 0.3 |
|---|---|---|
| 2, 2, 2 | 0.05 / 0.05 / -0.27 | -3.5 / -3.6 / -5.4 |
| 4, 2, 2 | -2.9 / -3.0 / -2.9 | -8.9 / -13.4 / -10.4 |
| 6, 3, 3 | -0.6 / -0.4 / -0.5 | -4.1 / -7.2 / -5.9 |
| 8, 4, 3 | -2.3 / -2.3 / -2.1 | not run |

At mild curvature the rules' variance error does not matter next to the normal approximation itself; at strong curvature it added 3 to 4.5 log points
to an error of 4 to 9. Suggestion, not applied: closed-form moments in `nlkf` at order 2 (they exist and cost little). Changing between the two
rules does not solve the problem.

**Unscented points drift outwards in larger models.** Their distance from the mean is `sqrt(alpha^2 (n + kappa))` standard deviations, n = states +
shocks (all of them, also those without a variance or without influence on the data). Dynare's default, `unscented_alpha` = `unscented_kappa` = 1, gives 1.7 for n = 2 and 7 for n = 48.
The default was kept (Jacob, 25 December 2026), with a warning for `nlkf` from n = 6 on if neither value is set. The better value is 3 - n, which keeps the points at
1.7. Two ways to ask for it:

```
estimation(order=2, filter_algorithm=nlkf, particle_filter_options=('unscented_kappa', -45), ...);   // n = 48: 3 - n
estimation(order=2, filter_algorithm=nlkf, particle_filter_options=('unscented_alpha', 0.2474, 'unscented_beta', 1.0612), ...);
```

The second form gives the same points and weights with positive values: alpha = sqrt(3/(n+1)), beta = 1 + 3/(n+1), kappa left at 1. Dynare 7.2 accepts only this one in the
estimation command, because its option check refuses a negative kappa; JDyn does so with `replicate_dynare_bugs`. Also as keywords of `Estimation` (`unscented_kappa=-45`) and as MATLAB
lines (`options_.particle.unscented.kappa = -45;`).

Log likelihood of `nlkf`, 80 periods, one observable `y = x + quadratic terms`, with k more shocks. Left: they do not touch the data, so that nothing should
change. Right: k more states that do. "Simulated" is the same filter with moments from simulation (60,000 to 200,000 draws):

| k | n | default | 3 - n | simulated | | k | n | default | 3 - n | simulated |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | -110.28 | -110.28 | -110.30 | | 1 | 4 | -98.93 | -98.81 | -98.78 |
| 4 | 6 | -111.01 | -110.28 | -110.31 | | 2 | 6 | -99.12 | -98.87 | -98.45 |
| 8 | 10 | -112.40 | -110.28 | -110.34 | | 4 | 10 | -99.52 | -99.00 | -98.72 |
| 16 | 18 | -115.95 | -110.28 | -110.31 | | 12 | 26 | -101.41 | -99.66 | -99.11 |

With 3 - n the weight of the central point can be negative, and the covariance of a period then need not be positive definite; a parameter vector for which it is not is rejected.

**The conditional and auxiliary filters look one period ahead.** With small measurement errors and a model whose shocks cannot be recovered
from current observables (the matrix A - BKC, K the regression of the shocks on the observables, has an eigenvalue above 1), the particles of `cpf` can diverge
when they are too few. In a linear model with 5 states, 2 shocks, 3 observables, 10% errors and an eigenvalue of 1.9, 2,000 particles gave an absurd likelihood;
100,000 were within 1.5 of the exact value. `sis` was wrong by thousands of points with 10,000 particles and by 4 or less with 400,000. Check any result with more particles.

**`cpf` weights.** `amisanotristani` (Dynare's default) is exact only in a linear model; `murrayjonesparslow` is unbiased at any order, but its weights
are not bounded: at curvature 1 one run in three diverged. `proposal_approximation=montecarlo` uses N/10 draws per particle; with few draws
(10 to 20) the weights have very heavy tails (one weight of 1,070 in 60,000 runs), so use at least some hundreds, or the sigma points.

**`resampling_method=smooth`** keeps the mean and covariance of the particles but breaks nonlinear dependence between states: at curvature 0.3 with
100,000 particles its error was +1.4 (standard error 0.3) where `kitagawa` had 0.0; the error does not vanish with the number of particles.

**Not available:** pruning with `cpf`, `gf`, `gmf`, `nlkf`; pruning at order 3 (pydyn has it for `sis` and `apf`); orders above 3 (pydyn has them); a smoother; new random numbers at each evaluation for
particle marginal Metropolis-Hastings (as in Dynare, every evaluation uses the same ones; `particle_seed` changes them).

## Missing observations (not in Dynare)

NaN in the data file is accepted by `sis`, `apf`, `cpf`, `gf`, `gmf` and `nlkf` at orders 2 and 3, with pruning (`sis`, `apf`) at order 2. Dynare
refuses missing observations at order > 1 ("particle filtering does not support missing observations"), and JDyn does too with
`replicate_dynare_bugs`. Setting up the estimation logs one note (`@info`), which is information, not a fault.

- In each period only the observed rows of the data, of the predicted observables and of H are used. `H[i, i]` is factorised for each pattern of missing
  values, once: with correlated measurement errors the factor of the submatrix is not the submatrix of the factor.
- In a period without observations the distribution of the state moves on with shocks; no weighting, no resampling, and the log likelihood gets exactly 0.
- `apf`: the first-stage density has the dimension and the covariance of the observed rows; there is no first stage in an empty period.
  `cpf`: the proposal uses the observed rows; in an empty period the shocks come from their own distribution.
- `gf` and `gmf` with Monte Carlo draws carry the draws through a run of empty periods instead of fitting a normal distribution in each.
- Under `replicate_dynare_bugs=true` the likelihoods are bit-identical to those of JDyn before this work (39 configurations, with and
  without Octave mode, on the RBC model of Dynare's particle tests).

**Long gaps.** With quadratic effects that accumulate in a persistent state, a normal distribution refitted every period loses variance. Worst case measured:
`s1 = 0.95 s1(-1) + e1`, `s2 = 0.9 s2(-1) + 0.1 s1(-1)^2 + 0.3 e2`; share of the true variance of `s2` after 1, 4, 8 and 12 empty periods:

| | 1 | 4 | 8 | 12 |
|---|---|---|---|---|
| `sis`, `apf` (20,000 particles) | 1.00 | 1.01 | 1.01 | 0.99 |
| `nlkf`, unscented | 1.00 | 1.38 | 0.89 | 0.64 |
| `nlkf`, cubature | 1.00 | 0.90 | 0.48 | 0.33 |
| normal refit with exact moments | 1.00 | 0.74 | 0.35 | 0.23 |

In models without that mechanism the loss was small (0.89 to 1.13 of the true variance at curvature 0.3). `gf` with Monte Carlo draws is protected in
empty periods, not in periods where only an uninformative series is observed.

## Trends, changing shock variances and the endogenous prior (not in Dynare)

Dynare has these three options for the Kalman filter only. At order 2 and above it stops with `observation_trends` and `heteroskedastic_filter`, and ignores `endogenous_prior` without a
message. JDyn honours all three with every nonlinear filter and with the online sampler, and says so once. With `replicate_dynare_bugs` it does as Dynare.

- `observation_trends`: the trend is taken out of the data before the filter runs.
- `heteroskedastic_filter`: each period has its own covariance matrix of the shocks. With `options_.particle.heteroskedastic_expectations = 'normal'` (default) the agents do not know it; with
  `'permanent'` they know the variances of the period and expect them to last for good.

**`filter_initial_state`.** Dynare ignores the block at order 2 and above (bug `initial-state-block-ignored`). JDyn takes the value as the mean of the state in period 0 and leaves the
covariance matrix of `nonlinear_filter_initialization` as it is. The mean is the stated value itself: the second-order constant that the filters add to the steady state without a block is not
added. States that the block does not name keep the mean that they have without it (steady state plus the constant). The same holds for `filter_algorithm = enkf` and for the online sampler.

<a id="endogenous-prior"></a>
### `endogenous_prior`

This section holds for the Kalman filter (order 1) and for the nonlinear filters. Code: `JDynCore/src/endogenous_prior.jl`, `pruned_moments.jl`. Tests: `test/test_endogenous_prior.jl`,
`test/test_pruned_moments.jl`. Names, defaults and messages are pydyn's.

The prior of Christiano, Trabandt and Walentin (2011) compares the variances of the observed series with those of the model. The difference is weighed with the sampling uncertainty of the
variances, which is estimated from the data (Newey-West, two lags). Parameters whose variances are far from the data get a penalty.

| Setting | Values | Meaning |
|---|---|---|
| `endogenous_prior_observations` | `all` (default), `after_last_gap` | Which observations count when some are missing. |
| `endogenous_prior_finite_sample` | `false` (default), `true` | Compare with the variance to expect in a sample of this length, not with the variance of the model. |
| `endogenous_prior_lags` | `2` (default), a number, `andrews` | Lags of the Newey-West estimate. `andrews` chooses the number by the rule of Andrews (1991) for Bartlett weights. |
| `endogenous_prior_variances` | `solution` (default), `first_order` | Nonlinear filters only: the variances at the order of the solution (orders 2 and 3), or those of the linear solution. |

```
options_.endogenous_prior_finite_sample = true;     // before estimation
options_.endogenous_prior_lags = 'andrews';
options_.particle.endogenous_prior_variances = 'first_order';
estimation(..., endogenous_prior);
```

```julia
Estimation(m; endogenous_prior=true, endogenous_prior_finite_sample=true, endogenous_prior_lags=12)
```

Dynare has none of these settings. With `replicate_dynare_bugs` any other value than Dynare's is refused.

**Missing observations.** Dynare uses only the periods after the last missing observation, and stops if fewer than about ten are left. JDyn uses every observation:

- The variance of a series is taken over the periods in which it is observed. Each series needs at least 10 observations.
- The sampling uncertainty takes only pairs of periods that are both observed.
- A note says once per run how many observations are used and how many Dynare would use.
- With complete data the numbers are Dynare's.
- `after_last_gap` goes back to Dynare's way. It is the default in Octave mode and with `replicate_dynare_bugs`. JDyn then says so if more than a quarter of the sample is lost, and names the series.
- Lags are periods of the model. A quarterly series in a monthly model has no neighbours within two periods, so its autocorrelation is not seen. Choose more lags; the note names such series.

**Finite samples.** The variance of a sample is taken around the mean of the sample. For a persistent series it is far below the variance of the model: an AR(1) with coefficient 0.99 and 120
periods has 31 percent of it on average. The prior then pulls towards less persistence although nothing is wrong. With `endogenous_prior_finite_sample` the target is the expected variance of a
sample with exactly the observed periods. It is computed from the autocovariances of the model, not simulated. JDyn recommends the setting once per run when the ratio is below 0.7 for a series.

- Random walks are allowed with this setting. Use `diffuse_filter`, or `nonlinear_filter_initialization=3`, for the filter.
- Refused is what has no value: a second unit root, a seasonal unit root, and (orders 2 and 3) a random walk that has a drift from the higher-order terms or that enters these terms.
- The setting corrects the target, not the uncertainty of the prior, which stays too small for very persistent series. More lags help. pydyn's guide has a table of the penalties at the true
  parameters.

**The rest.**

- Several series: the covariance matrix of the sample variances can fail to be positive definite, because Dynare divides the lag terms by the number of periods minus the lag. JDyn then divides all
  terms by the number of periods and says so. If that matrix is singular (a constant series, two identical series), JDyn stops. With `replicate_dynare_bugs` Dynare's matrix is used, and a negative
  determinant stops the run with Dynare's message.
- Above order 3 there is no formula for the variances: `solution` is refused.
- The variances are those of the pruned model, also when the filter itself does not prune. With OccBin constraints they are those of the linear model without the constraint.
- Without the finite-sample setting, models with a unit root are refused, as in Dynare.
- `analytic_derivation` is refused, as in Dynare. With `dsge_var` and with OccBin's inversion filter Dynare ignores the prior; JDyn adds it and says so. JDyn ignored the option with every OccBin
  filter until 29 December 2026, without a word: results of such runs change.
- Trends (`observation_trends`) are removed first. Measurement errors count as part of the model's variance. With `heteroskedastic_filter` the normal variances of the shocks are used.

## Temporal aggregates (mixed frequencies)

**Dropping rows is not enough for a quarterly average of a monthly variable.** NaN says "this variable was not observed this month". A published
quarterly figure is not the value of the third month; putting it there is a misspecified model. Add the aggregate to the model:

```
yq = (y + y(-1) + y(-2))/3;      // in every month: the average of the last three months
```

Declare `yq` in `varobs`, with its value in the third month of each quarter and NaN in the other two. Complete example at order 2:
`test/nonlinear/mixed_frequency_order2.mod` with `test/nonlinear/mixed_frequency_data.csv`. pydyn's test compares it with a particle filter on the model without `yq` that
carries the last two outputs and averages them itself: 63.22 (standard error 0.05) against 63.18 (0.05); `gf` with draws -0.05, `nlkf` -1.0, default `gf` +1.3.

- A sum or average of levels is linear in the model's variables, so the accumulator adds no approximation at any order. An average of logs, or
  a growth rate of averages, is another definition: write the one the statistical office uses. In a model in logs, `exp` in the accumulator's equation is
  approximated at the order of the solution.
- A stock observed at the end of the quarter needs no accumulator: NaN rows are right.
- A growth rate of quarterly averages needs five lags: `(y+y(-1)+y(-2))/(y(-3)+y(-4)+y(-5))`.
- Each lag is a state variable. The initial covariance of the states can become singular, which Dynare 7.2 rejects and JDyn accepts.

## The defects and the draft merge request !2672 of Dynare

Each defect has a section in README, "Dynare 7.2 bugs", under its id (the ids are pydyn's): `nlkf-predictive-density`,
`gf-measurement-timing`, `gf-weight-floor`, `gmf-measurement-timing`, `gmf-component-covariances`, `gmf-shock-mixture-variance`,
`cpf-proposal-state-space`, `cpf-murrayjonesparslow-timing`, `particle-apf-student-weights`, `particle-smooth-resampling`,
`particle-pruned-initial-state`, `nonlinear-singular-initial-covariance`, `particle-initialization-2-finite-check`. The corrections
follow the design of S. Adjemian's draft merge request !2672 (https://git.dynare.org/Dynare/dynare/-/merge_requests/2672, head
290f0fc0), with other numerics and with missing data. pydyn's docs/NONLINEAR_FILTERS.md compares the two item by item.

## Differences between JDyn and pydyn

| | JDyn | pydyn | Reason |
|---|---|---|---|
| Corrected likelihoods, missing data, registry ids, defaults | same | same | |
| Pruned particle filters at order 3 | refused | `sis`, `apf` | the pruned third-order transition was never ported to JDyn |
| Orders above 3 | refused | k-order filters | not ported |
| Ensemble Kalman filter (`enkf`) | not available | available | under trial in pydyn; not to be ported until that is decided |
| Purely backward model at order 2 or 3 | refused, as Dynare | accepted | JDyn's second-order solver keeps Dynare's restriction: add a dummy forward equation, `junk=0.9*junk(+1)` |
| Random numbers | `particle_rng=:julia` (default) or `:octave` | NumPy (default) or Octave | with `:octave` both draw Dynare-under-Octave's numbers and agree draw for draw; the default streams differ |
| Messages | `@warn` (sigma-point collapse, once per session), `@info` (missing data) | Python warnings of their own classes | language |

## Evidence

**JDyn's tests** (`test/test_nonlinear_corrected.jl`, references ported from pydyn's `tests/nlf_reference.py`, sharing no code with
the filters):

- Exact Kalman likelihood, linear models, 4 combinations of dimensions, measurement errors 1%, 10% and 50%, 2 data sets, six missing
  patterns: `nlkf`, `gf` (unscented, cubature) and `gmf` with one component differ by at most 1.2e-12 in any period; `gmf` with its 5
  components by 1.8e-4 in the total (one case).
- `sis`, `apf`, `cpf` on linear models with gaps: mean of exp(error) over 400 runs within 4 standard errors of 1.
- Order 2, gaps, against a bootstrap particle filter (60,000 particles, 4 runs), total log likelihood, absolute difference: `sis` 0.006,
  `apf` 0.02, `nlkf` 0.09, `gmf` (draws) 0.06, `gf` (draws) 0.17, `cpf` 0.34.
- `model(linear)` at orders 2 and 3 with gaps equals the order-1 Kalman filter (3e-14).

**Agreement with pydyn** (same Octave random numbers): 26 configurations on two random second-order models with gaps, per-period log
densities to 5e-12 relative or better; the estimation path on the mixed-frequency example at orders 2 and 3, 1e-11 relative. One
case is excepted: `sis` with smooth resampling on the second model is chaotic (a few particles carry all the weight; rounding grows about
tenfold a period, and a change of 1e-15 in the model moves the likelihood by more than 1e-8). It is compared over its first 6 periods,
and the smooth resampling itself on identical inputs (3e-14).

**Dynare 7.2** on a linear model with 2 states and 10% measurement errors, 120 periods (exact log likelihood -343.5), reproduced by
`replicate_dynare_bugs=true`, error of the log likelihood: `nlkf` -997, `gmf` -375, `gf` -253 (its 1e-6 weight floor hides part of the
timing error: -361 without it). `apf` -2.2 and `sis` -1.7 are within Monte Carlo noise of 5,000 particles; the corrected `nlkf` and `gf`
are exact and `gmf` is 1e-4 off.

**Not established:** accuracy on an estimated medium-size DSGE model; posterior distributions; series missing for a reason related to the
state (all the filters assume the gaps are not informative); `gmf`/`cpf` at order 3 against an independent reference (agreement with
pydyn only).

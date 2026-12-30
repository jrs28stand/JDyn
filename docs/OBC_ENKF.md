# Ensemble Kalman filter (occasionally binding constraints and second order)

## What it is

A filter and smoother that only needs to *simulate* the model. Each period it moves N members forward with their own
shocks, takes the mean and covariance of the members, evaluates a Gaussian density of the **observed** series and shifts
every member by a Kalman-type update. The idea for DSGE models with a lower bound is Boehl and Strobel's (JEDC 2024);
`JDynCore/src/obc_enkf.jl` is the port of pydyn's `enkf.py`, which carries econsieve's MIT notice. Tests:
`test/test_obc_enkf.jl`.

**The likelihood is an approximation that more members do not remove.** It is exact only for linear Gaussian models. On
`nk_occ.mod` with the bound, where the exact value is known, it was 10 to 11 below it at 400 and at 4,000 members (80
periods, measurement error 1% of variance), while the particle filter was within 0.1.

## When to use it, and when not

| Situation | Advice |
|---|---|
| First order with bounds | Prefer the piecewise linear Kalman filter (the default): in pydyn's checks it agreed with a particle filter far better. |
| Second order with bounds | For everyday estimation this filter, with the measurement error estimated; check key results with the particle filter (`docs/OBC_WHICH_FILTER.md`). For an accurate likelihood use the particle filter, `obc_filter='particle'` (`docs/OBC_PARTICLE.md`; one constraint, needs measurement error). This filter is faster but its likelihood is biased, less so with `density='importance'`. It is the choice for two constraints or a smoother. |
| Second order without bounds, missing data | pydyn: agreed with a particle filter on the small NK model; failed on a strongly nonlinear toy model. `nlkf`, `sis` and the other nonlinear filters accept gaps too: see `docs/NONLINEAR_FILTERS.md`. |
| Strongly nonlinear observables (squares dominate) | Do not use it. |

## How to switch it on

OBC models (first or second order, `obc_method='news'`; OccBin's own solver at first order):

```julia
e = Estimation(m; data=data, obc_filter="enkf", obc_method="news", obc_order=2, obc_enkf_members=400,
               mode_compute=0, mh_replic=0)
log_likelihood(e, theta)                    # posterior_mode, sample_posterior
r = obc_filter_result(e)                    # r.lik, r.binding_share, r.failed_periods
s = enkf_smoother_result(e, theta)          # s.smoothed, s.shocks, s.smoothed_std, s.piecewise, s.replay_gap
```

```
options_.occbin.obc_filter = 'enkf';
options_.occbin.obc_method = 'news';
options_.occbin.obc_order = 2;
options_.occbin.obc_enkf_members = 400;
```

With these lines, `estimation(..., smoother)` in `dynare()` fills the smoother's `oo_` results from the ensemble smoother.

Smooth second-order models (pruned rule): `estimation(order=2, filter_algorithm=enkf, ...)` with `enkf_<option>` keywords,
or in a .mod file `options_.particle.enkf = true;` and `options_.particle.enkf_members = 400;`. Their smoother is
`enkf_smoother_result(e, theta)`; the `smoother` option of the `estimation` command is refused there.

Missing observations are `NaN`. A period with nothing observed is propagated with shocks and adds nothing to the
likelihood. The defaults of existing runs are unchanged.

## Options (`obc_enkf_` or `enkf_` prefix)

"pydyn" marks reasons measured there and not re-run with JDyn.

| Option | Default | Meaning |
|---|---|---|
| `members` | 400 | Boehl and Strobel's number. pydyn, seed sd of the log likelihood with 1% measurement error: NKM 0.62 / 0.27 / 0.135 / 0.059 at 100 / 200 / 400 / 1000. |
| `update` | `sqrt` | Deterministic. `perturbed` draws random measurement errors (pydyn: same noise, no clear difference). |
| `draws` | `lhs` | Latin hypercube; `random`; `sobol` (JDyn: Dynare's Sobol points with a random digital shift). pydyn, seed sd on NKM: lhs 0.135, random 0.45. |
| `moment_matching` | on | Draws have mean 0 and covariance I in the sample. |
| `orthogonal` | on | Shocks are uncorrelated in the sample with the state variables and last period's shocks. Makes the linear filter and smoother exact for any N above the number of states and shocks. |
| `seed` | 0 | The same draws are used at every parameter value. |
| `max_failures` | 0.05 | Largest share of members that may have no solution in one period before the point is rejected. |
| `clip` | 0 (off) | Pulls in members far outside the 2.5-97.5% range. |
| `rotation` | off | Random rotation of the square-root update. pydyn: no clear gain. |
| `unbiased` | off | Ghurye-Olkin density. pydyn: no gain found. |
| `burnin` | 0 | OBC models: extra constrained periods before the sample. |
| `guided_start` | on | OBC models with `density='importance'`: the first period's density from members chosen with its data in view (below). |
| `initial_scale` | 1 | OBC models: standard deviations of the starting distribution, relative to the unconditional one (0 to 1). With states near a unit root many starting members may have no solution under the bound, and the point is rejected; a smaller value avoids that. It changes the model's assumption about the start, and so the likelihood. |
| `density` | `gaussian` | `importance` needs measurement error on every series (four search steps). pydyn, small NK model at order 2 with the bound: rms error of likelihood differences 0.7-0.9 against 5.4-5.6 for `gaussian`. For final results use the particle filter. |
| `threads` | 1 | JDyn only. The numbers do not depend on it. With 400 members on 2 cores, 2 threads were slower than 1. |

**Start of the sample with `importance` (26 December 2026).** The first period's density comes from members of its own, chosen with that period's data in view, with weights (`docs/OBC_PARTICLE.md`, "Start of the sample"). With many observed series and persistent states it was far too low before.

**Why `gaussian` is the default (settled 23 December 2026).** Near a bound `importance` is usually more accurate. Rms error of
likelihood differences, three data sets each, 1% measurement error (measured in pydyn, `gaussian` against `importance`): nk 1.7-2.2
against 0.5-0.7, NKM 0.6-3.1 against 0.15-1.15, bf 9.4 against 5.1. But it was twice as bad on one bf data set (8.2 against 3.8:
the ensemble after its Gaussian updates is wrong there, and the errors of `gaussian` happen to cancel), costs 3 to 8 times more, needs measurement error on every series, and adds noise where the bound never binds.

## Design notes

- **Initial ensemble**: the unconditional distribution of the unconstrained model (order 1: Lyapunov; order 2: also the
  pruned second-order states). With a news-method model it is one period after draws from that distribution, and that
  period's shocks are not orthogonalised, so the initial covariance has sampling error (on NKM with the shock sizes cut to a
  fifth, where nothing binds, this moved the log likelihood by 0.26 at 400 members and 0.03 at 4,000). A bound that binds often makes the distribution itself
  inaccurate; `burnin` runs constrained periods first.
- **Update**: one linear gain for all carried components (first-order, second-order, news effects, totals). Updated
  members therefore need not satisfy the model's nonlinear identities exactly.
- **Draws and reproducibility**: shocks, measurement errors, burn-in and proposal draws come from separate streams fixed by
  the seed and the period. The shocks are orthogonalised against the *state variables* and last period's shocks only, by a
  singular value decomposition that damps nearly dependent directions smoothly (no rank cut-off).
- **Smoothness in the parameters**: with the `regime` formulation a member can jump when it changes regime, and with
  orthogonal draws that moves all draws (pydyn: jumps up to about 0.01 in the log likelihood). Harmless for MCMC; if a
  gradient optimiser stalls use `mode_compute=7` or `8`.
- **Failed members** are replaced by other members and counted (`failed_members`, `failed_periods`).
- **Smoother**: ensemble Rauch-Tung-Striebel; shocks are smoothed by the same regression. `piecewise` is the replay of the
  mean smoothed shocks and `replay_gap` how far it is from the mean smoothed states.

## Differences from Boehl and Strobel / econsieve

- Missing data, and any number of shocks and observables.
- Shocks and measurement errors are drawn independently.
- Square-root update by default; Latin hypercube, moment-matched, orthogonalised draws.
- Smoothed shocks. **Not implemented**: their nonlinear path adjustment of the smoothed states (NPAS).

## Accuracy (measured with JDyn, December 2026)

**Linear Gaussian model** (`est_nk.mod`, 60 periods; no gaps, random gaps, empty periods, one series every 4th; with and
without measurement error; both updates; 30 members): log likelihood within 4e-13 of the Kalman filter, smoothed values
within 2e-14 of the Rauch-Tung-Striebel smoother.

**Against pydyn.** Given the same draws the two ports give the same numbers: NKM at orders 1 and 2 (`lcp`, `regime`,
perturbed, unbiased with clipping and burn-in, importance density, OccBin's solver; likelihood, smoother, shocks and
standard deviations within 1e-7), `nk` and the smooth second-order model `nl_rbc` (likelihoods within 2e-9). With their own draws, 400
members:

| Log likelihood: mean (sd) | seeds | JDyn | pydyn |
|---|---|---|---|
| NKM order 1, `lcp` | 10 | 1639.15 (0.16) | 1639.19 (0.12) |
| NKM order 2, `lcp` | 10 | 1639.27 (0.19) | 1639.30 (0.19) |
| bf order 1 | 100 | 577.34 (0.51) | 577.29 (0.50) |
| `nk` order 1 | 200 | 587.02 (1.04) | 587.13 (1.02) |

Differences between theta and 1.02 theta (common draws, 10 seeds): NKM order 1 11.21 (0.06), order 2 12.28 (0.07), bf
-11.58 (0.25); pydyn 11.18 (0.07), 12.31 (0.04), -11.67 (0.24).

**Far from the bound** (NKM, first 30 periods, against the piecewise Kalman filter): up to 4% of the members still reach the
bound, and the difference is -0.10 (sd 0.05 over 20 seeds) at 400 and at 1,500 members, in both ports. With half the shock
sizes and 4,000 members it is below 0.05.

**From pydyn's study, not re-run with JDyn** (pydyn `docs/OBC_ENKF.md`): equality with econsieve given the same draws; at
first order with the bound the level was 5 to 16 below a particle filter's and likelihood differences had rms errors of
1 to 9; at second order with the bound (`nk_occ.mod`, exact reference) level errors of 31 to 48 and difference errors of
2 to 11; on a strongly curved toy model errors of 10 to 40; parameter recovery on simulated NKM data (relative errors of
the modes at most 11%, like the piecewise Kalman and inversion filters).

## Speed

Since 30 December 2026 a likelihood evaluation runs on the numbers it needs only (`JDynCore/src/obc_lean.jl`; default mode, news method, orders 1 and 2, `update = sqrt`,
`density = gaussian`, no `clip`, `rotation`, `unbiased` or cubature; everything else and the Octave mode run the general code). Method, draws and tolerances are the
same, and the log likelihood differs by about 1e-14 of its size. The filtered means are computed when they are read. `JDyn.JDynCore._SF_LEAN[] = false` switches it off.
Milliseconds of processor time per likelihood, 400 members, one thread, on `bench/filters` (Smets-Wouters with the bound and a financial block: 39 variables, 16 states, 10 shocks,
10 series, 110 quarters, the bound binding in 33% of them):

|  | before | now | pydyn |
|---|---|---|---|
| ensemble, order 1, `regime` | 53.9 | 30.6 | 36.3 |
| ensemble, order 1, `lcp` | 49.3 | 26.6 | 32.7 |
| ensemble, order 2, `regime` | 178 | 142 | 167 |

The figures before that. Seconds per likelihood with 400 members, one thread, same machine (2 cores):

| | periods | JDyn | pydyn |
|---|---|---|---|
| NKM order 1, `lcp` / `regime` (24 December 2026) | 120 | 0.13 / 0.26 | 0.22 / 0.56 |
| NKM order 2, `lcp` / `regime` (24 December 2026) | 120 | 0.28 / 0.23 | 0.25 / 0.97 |
| bf order 1 | 100 | 0.37 | 1.56 |
| bf order 2 (a faster host) | 100 | 0.25 | 1.40 |
| `nk` order 1 / 2 / 2 `regime` (same faster host) | 80 | 0.03 / 0.05 / 0.17 | 0.11 / 0.14 / 0.33 |

## Known limits

- Biased likelihood near a bound, and no member count cures it.
- Gaussian forecast: cannot represent two modes.
- `filter_initial_state`: the members start around the state that the block sets (states that it does not name keep the mean that they have without it), with the spread of the unconditional
  distribution. At order 2 the mean is the stated value itself, without the second-order adjustment. Not with `burnin`.
- `heteroskedastic_filter`: each period's shocks have the variances that `heteroskedastic_shocks` sets, in the filter and in the smoother. The decision rules and the distribution of
  the state before the sample keep the ordinary ones.
- No NPAS adjustment; order 3 and estimated initial states are refused; `lik_init` other than 1 is refused.
- With no measurement error the forecast variance of a rate at its bound can vanish. A small measurement error on the
  policy rate is advisable.
- pydyn's reference particle filter (`enkf.particle_filter`, bootstrap and guided) is not ported.
**Starting draws (30 December 2026).** The first-order states before the sample are the standard deviations times the symmetric root of their correlation matrix times standard normals. Before, it was
the symmetric root of the covariance matrix, so that the draws, and with them the numbers for a given seed, depended on the units of the states. Models with one state keep their numbers.


# DynareOBC's features in JDyn: how to use them

Ports of pydyn's `obc_rss.py`, `obc_ho3.py` and `obc_irf.py`. Every difference from DynareOBC, and between the two ports, is in
`docs/OBC_DYNAREOBC_DIFFERENCES.md`; derivations and exact definitions are in pydyn's `docs/OBC_ACCURACY.md` and
`docs/OBC_IRFS_MOMENTS.md`. All of them need `obc_method = :news`; defaults leave OccBin's behaviour unchanged.

Each option is a keyword of `simulate` (and of `irf_occbin`), or a native line `options_.occbin.<name> = ...;` of the .mod file.

## Accuracy options

| Option | Values (default first) | Meaning |
|---|---|---|
| `obc_order` | 1, 2, 3 | order of the pruned solution (3: preprocess with `output="third"`) |
| `obc_linearisation` | `:steady_state`, `:rss`, `:mean` | point of the first-order approximation: the risky steady state or ergodic mean from the order-2 or order-3 solution (needs `obc_order >= 2`); a point that violates the bound is an error |
| `obc_pruning` | `:dynare`, `:lan_meyer_gohde` | where the pruned components start: at zero (as `stoch_simul`), or at the ergodic mean (DynareOBC). The recursion is the same |

```julia
r = simulate(ob, shocks; obc_method=:news, obc_order=3, obc_cubature=true)
r = simulate(ob, shocks; obc_method=:news, obc_order=2, obc_linearisation=:rss)
```

## Impulse responses (`obc_irf`)

`obc_irf = "occbin"` (default: Dynare's `occbin.irf`, `periods + 1` rows), `"fast"` (DynareOBC's default: the expected path from
the mean state, the bounds solved once), `"mean"` (DynareOBC's `SlowIRFs`), `"median"` (`MedianIRFs`). The last three give
`periods` rows, deviations from the centre `res.offsets[(shock, sign)]` (levels).

| Option | Default | |
|---|---|---|
| `obc_irf_replications` | 50 | `mean` / `median` |
| `obc_irf_drop` | 100 | burn-in of `mean` / `median` |
| `obc_irf_shock_scale` | 1 | multiplies the symmetric square root of the shock covariance |
| `obc_irf_around_zero` | false | offsets zero |
| `obc_irf_seed` | 0 | |
| `obc_irf_shocks` | drawn | keyword only: `(replications, obc_irf_drop + periods, n_exo)` |
| `obc_irf_periods` | 40 | mod file only (in Julia: `periods`) |

```julia
res = irf_occbin(ob; periods=24, obc_irf="fast", obc_method=:news, obc_order=3)
res[("e", "pos")].piecewise                 # with the bounds;  .linear: without
```

## Simulated moments (`obc_moments`)

```julia
r = simulate(ob, shocks; periods=size(shocks, 1), obc_method=:news, obc_moments=true, obc_moments_drop=100)
r.moments.mean, r.moments.var, r.moments.autocorr, r.moments.binding_share
JDyn.obc_simulated_moments(y; drop=100)           # DynareOBC's DispMoments of any (periods, variables) matrix
```

`mean`, `var` (divisor T), `std`, `variance`, `skewness`, `kurtosis` (excess), `corr`, `autocorr` (lags 1 to 5), `nobs`,
`binding_share`, `drop`. Every simulated period needs a row of shocks, and at least 7 periods must remain after the drop.

In a .mod file, `occbin_solver` stores `oo_.occbin.moments` (`options_.occbin.obc_moments = true;`; with
`obc_moments_periods = N` they come from a separate random simulation of N periods) and, for `obc_irf` other than `occbin`,
`oo_.occbin.irfs.<variable>_<shock>` (positive shocks), `irfs_without_bounds` and `irfs_offsets`. An `obc_moments_*` or
`obc_irf_*` line without the option it belongs to is an error.

## Integer-programme time limit (`obc_milp_time_limit`)

Seconds per integer programme of a simulation; default 30; 0: no integer programme; `Inf`: none. A search stopped by the limit
says "cut short": nothing has been proved, and a solution it was holding is not used. Refused with `obc_method = :occbin`.
Inside cubature the separate `obc_cubature_milp_time_limit` applies.

## Cost (measured on Dynare's NKM example, one core; pydyn in brackets)

| | ms per period |
|---|---|
| order 1, 2, 3, LCP | 0.016, 0.016, 0.019 (0.043, 0.060, 0.101) |
| order 1, 2, 3, regime | 0.012, 0.024, 0.028 (0.051, 0.108, 0.144) |
| order 2 around `:rss` / `:mean`, LCP | 0.02 to 0.03 (0.04) |
| order 2 cubature, level 7, LCP / regime | 0.045 / 0.75 (0.61 / 1.03) |

IRFs (30 periods, 2 shocks, both signs): fast 0.5 to 3 ms (2 to 18); mean, 10 replications and 20 periods of burn-in, LCP 6 to
15 ms (11 to 31), regime 17 to 48 ms (25 to 48). The regime formulation with cubature allocates about 320 KiB per period and is
16 times slower than the LCP with cubature; it has not been optimised.

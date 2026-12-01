# Runtime performance and memory (branch runtime-perf, from main 8ee0d22)

Rule kept throughout: bit for bit, or behind an option that defaults to Dynare's behaviour. Everything below is bit-identical to main.
Machine: 2 cores, 7 GB; one Julia process at a time; benchmarks single-threaded (`OMP/OPENBLAS/JULIA_NUM_THREADS=1`).

## What changed
1. **MCMC memory blow-up (Trend_prefilter_MC, Trend_prefilter_first_obs_MC, Trend_loglin_no_prefilt_first_obs_MC).** Not the Metropolis run
   (400 draws take 5 s) and not the 100 stored smoother draws (2.6 MB each). The posterior stage computed, for every smoothed/updated/
   constant/trend/filtered series, the 512 x 2 x T kernel density (`moments_posterior_density.indicator` is on by default): 82 MB per
   variable at T = 10,000, about 27 series, held twice (SeriesDistribution plus the copy in `oo_`) plus permutedims temporaries.
   Fix (src/posterior_moments.jl): `LazyDensity <: AbstractArray{Float64,3}` keeps the draws (draws x periods) and computes the identical
   array on first read (one cached); used only when 2*gridpoints*T >= 2e6 elements, shorter series stay ordinary arrays. The acceptance
   worker (like Octave's `accept_save`) drops arrays over 5e6 elements without materialising them. Draw stacking is done in place
   (no cat/permutedims/index copies). Side effect: the 100 x 10,000 posterior smoother stage no longer spends ~75 s on densities nobody reads.
2. **Kalman filter** (src/kalman.jl `kalman_filter`, no missing data, 2-d QQ): preallocated work matrices/vectors, same BLAS calls
   (`mul!` on plain `Matrix`; `T*X*Tt` is `(T*X)*Tt`, as `_tri_matmul` does for square operands).
3. **steady_state_reuse** (default on, exact; `JDyn.STEADY_STATE_REUSE[] = false` or env `JDYN_STEADY_STATE_REUSE=0` to recompute at
   every evaluation). JDyn's steady state does not warm-start from the previous evaluation (it starts from initval / steady_state_model),
   so the steady state and first-order solution are a function of (model parameters, exo steady state, initval, qz options) and are reused
   when only shock / measurement-error parameters move (coordinates of numerical gradients and Hessians, Gibbs-type steps). Little effect
   in RWMH (all parameters move).
4. `JDYN_MEMTRACE=1` prints live/max-RSS checkpoints (/tmp/memtrace.log) in the MCMC stage and the posterior smoother.

## Exactness checks
* Trend_prefilter_MC reduced (20 draws, P_obs, steps 1,2; 193 oo_ entries incl. 21 lazy density arrays): bitwise equal to main
  (only the optimiser runtime differs).
* kalman_filter on 5 random systems (plain, missing data, 3-d QQ): bitwise equal lik vectors.
* B11/B13/B14 fingerprints (loglik, mode, posterior mean): sha1 of the bits equal before and after.
* Full test suite on the branch (default workload, fresh process): all passed.

## Memory (accept worker, fresh process, peak RSS of the whole worker incl. warm-up)
| file | main | branch |
|---|---|---|
| Trend_prefilter_MC | killed (OOM) after ~370 s, 4.6-6.2 GB | ok, 2.08 GB |
| Trend_prefilter_first_obs_MC | killed, 4.8 GB | ok, 1.68 GB |
| Trend_loglin_no_prefilt_first_obs_MC | killed, 4.9-5.5 GB | ok, 1.73 GB |
| other Trend_*_MC (run with --all) | n/a | ok, 1.8-2.1 GB |
| filter_step_ahead/fs2000_filter_step_ahead_bayesian | 1.51 GB | 1.34 GB |
| smoother2histval/fs2000_smooth | 1.53 GB | 1.47 GB |
| TaRB/fs2000_tarb, fs2000ns_uncorr_ME | 0.74, 0.85 GB | 0.78, 0.86 GB |

About 1.6-1.9 GB of every number is the worker's JIT compile footprint (the first estimation call compiles for 100+ s), not data.
Verdicts of the three files stay `wrong` for `posterior_std_at_mode` NaN fields (not chased).

## Tier-2 benchmarks (bench/rperf/bench.jl; cold = first call in fresh process, warm = median)
| bench | main cold / warm / alloc | branch cold / warm / alloc |
|---|---|---|
| B11 Smets-Wouters 2007 loglik (40 states, 7 obs, 230 per.) | 4.6 ms / 4.4 ms / 10.7 MB | 3.0 ms / 2.8 ms / 1.8 MB |
| B13 fs2000 posterior mode, dynare() end to end | 7.59 s / 0.648 s / 347 MB | 8.61 s / 0.586 s / 121 MB |
| B14 fs2000 RWMH 2 x 20,000, dynare() end to end | 28.5 s / 19.57 s / 27.0 GB | 22.9 s / 11.73 s / 7.3 GB |

(B14 cold is dominated by compilation; Octave re-timing not done.) B11 needs three unused SW parameters set (ccs, cinvs, crdpi are
NaN in the file; JDyn rejects NaN parameters, Dynare's own run accepts them): the bench sets them to 0.

## Full acceptance sweep (--jobs 1, Octave RNG) vs /home/claude/accept_perf2, same scope
Verdicts (846): match 360 -> 363, wrong 137 = 137, partial 74 -> 73, port-error 36 -> 34. No lost matches. Changes:
Trend_prefilter_MC port-error -> wrong (now runs; NaN std fields), OSR_planner_objective, osr_example_param_bounds wrong -> match,
osr_obj_corr_algo_9 port-error -> match (not touched by this work; earlier-sweep noise/other main changes), optimizers/fs2000_9
partial -> wrong: main 8ee0d22 gives the same output as the branch sweep; the mode_compute=9 (CMA-ES) run is not reproducible
(one rerun gave log density 1210.7 instead of 1115.5), so it is noise, not a regression.
Tier-1 timing (571 files with a first_s in both): sum first_s 2371 s -> 1465 s (mostly the three Trend files, 249/352/killed ->
40/25/26 s, and a lower compile load on the run order); sum second_s 636 -> 602 s. Warm gains: fs2000ns_uncorr_ME 17.9 -> 0.8 s (earlier
sweep ran it concurrently), fs2000_tarb 9.3 -> 5.3, fs2000_8 3.8 -> 1.8. A/B on kalman_initial/fs2000_kalman_initial (main vs branch vs main):
33.1 / 31.7 / 31.3 s second_s, i.e. the apparent +15% on the smoother-heavy files in the table is run-to-run noise.
Slowest by first_s now: fs2000_filter_step_ahead_bayesian 42 s, Trend_prefilter_first_obs_MC 40, fs2000_kalman_initial 40, dynrbc 39,
NKM_0_std_shocks 36, fs2000_smooth 33, Trend_prefilter_MC 26, Trend_loglin_no_prefilt 25, ls2003_bayesian 19, rbcii 17 (full list in the sweep json).

## Tried / not done
* parallel_workers: not added. 2 cores, and bit-identical chains need per-chain RNG streams with the Octave RNG state copied back; left for later.
* Rewriting `_smoother_multivariate` (allocates ~400 MB per 10,000-period draw: P as a 3-d array, per-period matrices) and the
  per-draw `smooth()` result: not done; exactness risk and no longer the bottleneck after the density fix.
* Lyapunov back-substitution, Schur caching, GIRF batching: did not appear above ~7% in profiles (B14), not done.

## Further ideas seen in profiles
1. Smoother over draws: preallocate P/a/L per call (400 MB garbage per call), reuse across draws.
2. `_forecast_error_inverse` with pp >= 3 does two LU factorisations per period (`inv` then `det`); one shared LU is bit-identical for non-triangular F (B11: ~8%).
3. `first_order`/`solve_linear_re` allocate ~150 KB per call (B14: 36% of time is solve); in-place QZ/Jacobian buffers.
4. First-call compile is 100+ s for an estimation file in a fresh process; widening the precompile workload (prefilter, smoother, MH paths) would cut cold times and the 1.6 GB compile footprint.
5. `dynare()` interprets the MATLAB data generation in the Trend files (~18% of their warm time).

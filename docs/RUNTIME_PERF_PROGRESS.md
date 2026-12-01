# Runtime performance work: progress log (branch runtime-perf, from main 8ee0d22)

Rule: bit for bit, or behind an option that defaults to Dynare's behaviour.

## Phase 1: MCMC memory blow-up (Trend_*_MC)

Findings (Trend_prefilter_MC, fresh `julia` process, Octave RNG):
- The Metropolis run itself is cheap (400 draws in 5 s). Memory grew in the posterior stage, `posterior_smoother_statistics`
  (100 draws x 10,000 periods).
- Per-draw storage is small (2.6 MB/draw, 260 MB for 100 draws). What exploded is the posterior kernel density:
  `moments_posterior_density.indicator` is true by default, so every `SeriesDistribution` carried a (512 x 2 x 10000 x nvar) array
  (82 MB per variable-series, ~27 series = 2.2 GB), then `_store_series!` copied it into `oo_` (second copy), and
  `series_distribution` made 2-3 transient permutedims copies. Dynare's own `accept_save` drops arrays over 5e6 elements.
- Fix: `LazyDensity <: AbstractArray{Float64,3}` (src/posterior_moments.jl) holds the draws (draws x periods, 8 MB) and
  computes the identical array on first read (one cached). Used only when 2*gridpoints*T >= 2e6; shorter series are plain arrays as before.
  The acceptance worker's `length(x) > 5e6` filter skips them without materialising.
- Separately: ~2.2 GB of the process peak in a fresh process is the JIT compile of the first estimation call (142 s of the 150 s
  first call are compilation), not data.

Status log
- [x] diagnosis (memtrace instrumentation behind JDYN_MEMTRACE, src/posterior_moments.jl `_memtrace`, src/mcmc_stage.jl)
- [x] fix committed (lazy density + in-place stacking) and pushed. Bit-for-bit check: 193 `oo_` entries of a reduced Trend_prefilter_MC run
  (20 draws, P_obs only, steps 1,2; 21 density arrays, lazy path) identical (`reinterpret(UInt64)` equal) before/after; only the optimiser runtime field differs.
- [x] results (accept worker, fresh process, `JDYN_ACCEPT_RNG=octave`, peak RSS sampled every 3 s, whole worker incl. warm-up):

| file | before (main 8ee0d22) | after |
|---|---|---|
| Trend_prefilter_MC | killed (OOM) ~370 s, 4.6-6.2 GB | ok, 88 s, 2.08 GB |
| Trend_prefilter_first_obs_MC | killed, 4.8 GB | ok, 86 s, 1.68 GB |
| Trend_loglin_no_prefilt_first_obs_MC | killed, 4.9-5.5 GB | ok, 82 s, 1.73 GB |
| Trend_loglin_prefilt_first_obs_MC (--all) | n/a | ok, 92 s, 1.82 GB |
| Trend_loglinear_no_prefilter_MC (--all) | n/a | ok, 100 s, 1.86 GB |
| Trend_loglinear_prefilter_MC (--all) | n/a | ok, 88 s, 2.08 GB |
| Trend_no_prefilter_MC (--all) | n/a | ok, 88 s, 1.91 GB |
| filter_step_ahead/fs2000_filter_step_ahead_bayesian | 1.51 GB, 106 s | 1.34 GB, 102 s |
| smoother2histval/fs2000_smooth | 1.53 GB, 87 s | 1.47 GB, 94 s |
| estimation/TaRB/fs2000_tarb | 0.74 GB, 40 s | 0.78 GB, 44 s |
| kalman/likelihood_from_dynare/fs2000ns_uncorr_ME | 0.85 GB, 36 s | 0.86 GB, 46 s |

  (most of each time is first-call JIT compilation: second calls take 25 s for Trend_prefilter_MC. Verdicts of the three files
  stay `wrong` for posterior_std_at_mode NaN fields, as before; not chased.)

## Phase 2
- [x] benchmarks bench/rperf/bench.jl (b11 SW-2007 one likelihood, b13 fs2000 posterior mode, b14 fs2000 RWMH 2x20,000), fingerprints of results (sha1 of bits).
- [x] kalman_filter fast path: preallocated work matrices and vectors, same BLAS calls (`mul!` on plain Matrix; 3-argument `*` of square matrices is `(T*X)*Tt`).
  Checked bitwise on 5 random systems (plain, missing data, 3-d QQ) vs main, and on the B11/B13/B14 fingerprints.
- [x] steady_state_reuse (default on; `JDyn.STEADY_STATE_REUSE[]=false` or env JDYN_STEADY_STATE_REUSE=0 turns off): src/estimation.jl `solve`.
  JDyn's steady state does not warm-start (initval/steady_state_model are the start every time), so reuse keyed on (parameters, exo steady state, initval, qz options) is exact.
- Suite (default workload, fresh process) after these changes: all passed (SUITE-RC 0).
- Tier-2 (single thread, idle, cold + median of 5 warm), main 8ee0d22 vs branch:

| bench | main cold / warm median / alloc | branch cold / warm median / alloc |
|---|---|---|
| B11 SW-2007 loglik (40 states, 7 obs, 230 per.) | 0.0046 s / 4.4 ms / 10.7 MB | 0.0030 s / 2.8 ms / 1.8 MB |
| B13 fs2000 posterior mode (dynare() end to end) | 7.59 s / 0.648 s / 347 MB | 8.61 s / 0.586 s / 121 MB |
| B14 fs2000 RWMH 2x20,000 (end to end) | 28.5 s / 19.57 s / 27.0 GB | 22.9 s / 11.73 s / 7.3 GB |

  (cold = first call in a fresh process: dominated by compile; the default build has the estimation precompile workload.)
  Fingerprints (mode, posterior mean, loglik) identical.
## Phase 3
- [ ] full sweep -> /home/claude/accept_rperf_full

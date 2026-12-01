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

# ports7 progress (branch ports7, from origin/main b89c058)

## 1. kernel-density-repeated-draws-tolerance
- New `JDynCore/src/repeated_draws.jl` (`RepeatedDraws`, `_repeated_draws_correction`), registry entry, README section regenerated.
- `_posterior_density(...; repeats)`: Dynare's value rule when `repeats === nothing`; corrected sum_g k_g^2/n over groups of identical parameter-draw rows otherwise; `dynare_bug` warns only where the two differ; `replicate_dynare_bugs` keeps Dynare's.
- Wired: oo_.posterior_density (pooled kept draws), plots (PriorsAndPosteriors), pm3 densities (B sub-draws / prior draws), theoretical moments (theta), MeanForecast (sub-draws), PointForecast/PointForecastME (all distinct).
- Upper triangle only for covariance / contemporaneous correlation (`moment_family(pair_only=true)`).
- bandwidth -2 remains refused (documented in the registry text).
- Tests: test/test_posterior_density_repeats.jl, test/test_dynare_bugs.jl (registry).

## 2. steady_state_introduced_nan (Dynare info 24)
- `steady_state_introduced_nan` in steady.jl, applied after the steady-state file / steady_state_model (as evaluate_steady_state_file.m, before the residual check); `SteadyStateError.code == 24` -> linear reject(24, 0.1), nonlinear _NLReject(24, 0.1), prior command info 24. The old "any non-finite parameter" check in `solve` and the nonlinear path is gone.
- Test: test/test_ports7.jl.
- acceptance (single id, tag ports7): moments/fs2000_post_moments match (worker load 390 s after source change)

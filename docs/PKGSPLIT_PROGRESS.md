# Package split (JDynCore + JDyn): progress log

Branch `pkgsplit` (from main f334cac). Goal (Jacob, 8 Dec): precompile in two processes one after the other so the peak
resident memory is the larger of two steps, not both together. Julia 1.12.7, 2 cores, 8 GB box, stacked depot
`JULIA_DEPOT_PATH=/tmp/split_depot:/root/.julia`, JDyn cache deleted before each build. Tools: `tools/split/`.

## Log

- 14:00 Baseline, main layout (`tools/split/baseline.sh`, `pcmeasure.py`): order1 231 s / 2.83 GB peak; estimation 413 s / 3.72 GB peak
  (the `Pkg.precompile` of the sampling harness also builds 69 dependencies on a fresh first depot; the figures are for the JDyn process only).
- 14:15 Layout: `git mv src JDynCore/src` (+ `deps/`, `Artifacts.toml`), module renamed `JDynCore`; root `JDyn` is a wrapper (`src/JDyn.jl`)
  that `import`s every name of JDynCore (exported or not) and re-exports the exported ones; `[sources] JDynCore = {path="JDynCore"}`.
  Core runs the order1 workload only; the estimation step moved to JDyn.
- 14:40 First split build: JDyn's image held almost nothing of the estimation step (5 MB; first estimation 93 s instead of 12 s).
  Cause (mini reproduction in /tmp/mini, two packages): Julia keeps in a package image the specializations of another package's methods
  only when they were inferred statically from this package's own code or named in `precompile`; specializations compiled by runtime
  dispatch, and everything reached through `Base.invokelatest` (the 20-call-site cut in `_run_in_place!`), are dropped. Methods the
  package owns are always kept, which is why the monolith never saw this.
- 15:00 Fix: workload function owned by JDyn, an explicit `precompile` of `_estimation!`, and `src/precompile_statements.txt`
  (490 `precompile(Tuple{...})` lines: what a process holding only the precompiled JDynCore compiles while running the estimation
  workload model; written by `tools/split/gen_statements.jl`). First calls back to the monolith's or better.
- 16:00 Final builds and measurements: docs/BUILD_PERF.md section 10. Fresh `Pkg.add` of both specs works; JDynCore then JDyn, no overlap.
- 18:00 Full suite: 5 files failed, all `JDyn.Random` / `JDyn.SpecialFunctions` / `JDyn.JSON` (modules JDynCore imports were not forwarded).
  Fix: `names(...; imported=true)` plus the same `using`s in JDyn. The 5 files rerun: all passed; the other files passed in the full run.

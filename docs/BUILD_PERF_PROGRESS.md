# BUILD_PERF progress (phase 1: measurement and design; no src/ changes)

Branch build-perf (merged main cef99e8 = parity5). Tools in tools/perf/. Raw timings: tools/perf/timings2.log (quiet box, loadavg ~1, only these runs).

- [x] tools/perf: env.sh, timeit.py (wall/cpu/maxrss/loadavg), case.jl + bench.sh (fresh-process first-call cases), depgraph.py, funcsizes.py
- [x] fresh depot /root/jl/perfdepot (symlinks to ~/.julia sources, own compiled/); analysis env /root/jl/perfenv (SnoopCompile, PrettyTables, Revise)
- [x] 1. baselines (after merge): JDyn precompile none 114 s / order1 289 s; first-call cases in timings2.log
- [ ] 2. profiling: per-file include timing (copy in /root/jl/prof), SnoopCompile inference on first calls, invalidations, @time_imports
- [ ] 3. cheap fixes
- [ ] 4. split design
- [ ] 5. runner test
- [ ] docs/BUILD_PERF.md, commit, push

# BUILD_PERF progress (phase 1: measurement and design; no src/ changes)

STATUS: phase 1 complete. Deliverable: docs/BUILD_PERF.md. Phase 2 (implementation) waits for review by the main session.

Branch build-perf (merged main cef99e8 = parity5). Tools in tools/perf/, raw logs tools/perf/timings2.log and tools/perf/results/.
Scratch (not in repo): /root/jl/perfdepot (fresh depot), /root/jl/perfenv (SnoopCompile), /root/jl/prof/jdyn (instrumented copy, experiments E1-E5), /tmp/perfmods (case models).

- [x] 1 baselines (none/order1/none-fixed, first-call cases, RSS, load)
- [x] 2 profiling (per-file include times, SnoopCompile inference by module/file/owner, invalidations, time_imports, dependency install costs)
- [x] 3 cheap fixes ranked (fix 1 and hub-cut E5 measured)
- [x] 4 split design incl. [sources] mock-repo test, verdict
- [x] 5 runner tested (works, 3-4 s edit cycle)
- [x] docs/BUILD_PERF.md written, committed, pushed

To resume phase 2: implement fix 1 (src/precompile.jl last line), then fix 2 (invokelatest cut in results.jl:_run_in_place! + estimation workload level).

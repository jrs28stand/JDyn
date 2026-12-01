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

## Phase 2 (branch build-perf2, from main ad50aee)
- [x] fix 1: precompile.jl skips the workload for none (none precompile 18-20 s, RSS 0.54 GB, first dynare(w) 115 s)
- [x] fix 2: invokelatest cut in results.jl:_run_in_place! (20 sites) + level "estimation" (e.mod fixture: RBC, 1 observable, 80 points; _WorkloadModel2 in model.jl)
      measured (CPU, 2 cores shared): estimation level precompile 271-304 s; first w 9.3 s, sw 14.6, fs2000 o2 15.3, fs2000 estimation 13.4 s (was 25-27), RSS 0.65-0.7 GB
- [x] default level: code default stays order1 (150 s precompile); estimation level (270 s, first estimation 10 s) is opt-in: decision for the main session
- [x] fix 4 (-3.3 s first dynare), fix 3 (moments order3 invokelatest, assign_index nospecialize: -1.6 to -2.4 s on sw/fs2000 o2). Other nospecialize candidates: owner table shows only ~4.5 s JDyn-owned inference left, not worth it
- [x] suite default workload, fresh process: all passed (rc 0). Timing inflated (shared cores), not a build timing
- [ ] acceptance sweep perf2: running (started 14:02, --jobs 1, out /home/claude/accept_perf2); then compare with /home/claude/accept_parity5_rng
- [x] README + BUILD_PERF.md development loop (section 8)

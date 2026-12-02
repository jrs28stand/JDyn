# Memory use of long-lived JDyn processes

Why: the kernel killed Julia processes (3.2-3.4 GB resident) when two heavy jobs (the test suite, an acceptance sweep) shared the
sandbox's ~7-8 GB cgroup. Numbers below: Julia 1.12.7, 2 cores, fresh process per row, MB. Scripts were scratch (/tmp/mem); the
procedure is in `docs/MEMSAVE_PROGRESS.md`.

## Where the memory goes

| | RSS | live (`gc_live_bytes` after `GC.gc(true)`) |
|---|---|---|
| `using JDyn` | 527 (anon ~230, file-backed image ~300) | 32 |
| + first `dynare()` example1 (12.4 s; second call 0.4 s) | 685 | 38 |
| + nk_baseline (11.4 s) | 702 | 40 |
| + SW 2007 stoch_simul (7.7 s) | 628 | 38 |
| + fs2000 estimation (27.5 s) | 776 | 54 |
| + fs2000 mode (11.5 s) / mode + 2x4000 RWMH (15.9 s) | 685 / 677 | 38 / 40 |
| 30 different small stoch_simul models in one process | 527 -> 835 (about 10 MB per extra model) | 32 -> 59 |
| the test suite, one process | 900 after the first file -> 3730 at the end, peak 3.5-3.9 GB | 89 -> 1070 |

* One model's generated code is cheap (10 MB for a further small model). The big numbers come from the *JDyn code itself* being
  compiled on first use of each feature (OBC, plots, identification, estimation, MCMC, ...): live data is a third of the resident
  size; the rest is machine code and malloc arenas. A test suite or a sweep touches every feature, hence 3+ GB; a user who runs a
  few models and one estimation stays near 0.7-0.8 GB.
* `Model`/`ModelFunctions` hold the generated functions in abstract `::Function` fields, so JDyn code is not specialised per model
  (12 further models add 300 specialisations to 3900). Nothing to fix there.
* The transient peak of a single file (test_parity5.jl: +1.2 GB inside a 2.7 GB process, 1.7 GB alone) sets the process peak more
  than retention does.

## Candidates on the memory / performance grid

| change | memory | cost | verdict |
|---|---|---|---|
| Workspaces freed (`_PF_HOST_WS` held each workspace through its own weak key) | live data -30% at the end of the suite (1070 -> 716); old workspace + model + generated module now collectable | none | ACCEPTED, on by default |
| `malloc_trim` at the end of `dynare()` (at most once a second) | -70 MB over 30 small models; suite end 3.73 -> 2.8 GB with the leak fix | none measurable (loop 54.3 vs 55.4 s) | ACCEPTED, on by default |
| `GC.gc()` + trim after each `dynare()` | nothing beyond trim (759 vs 767 MB over 30 models) | +17 s per 32 models | REJECTED (was the `:efficient` mode; removed 2 Dec, Jacob's grid) |
| `@compiler_options` in the generated module: `optimize=0 compile=min infer=false` | 831 -> 799 MB over 30 models (about 1 MB per model) | B11 loglik 3.1 -> 3.7 ms (+20%), results bit-identical | REJECTED (little gain, real cost on the hot path) |
| `optimize=0` alone / `compile=min` + `infer=false` | 836 / 801 | `o0` B11 2.8 ms (no change) | REJECTED (no gain / same as min0) |
| cache generated modules by content hash | not implemented: repeated loads of the same file recompile only the generated functions (0.4 s second call); a cache pins compiled code | | NOT DONE |
| type-erased function wrappers | not needed: the fields are already abstract | | NOT NEEDED |
| `--heap-size-hint` | peaks are compile transients, not GC garbage; not adopted | | NOT ADOPTED |
| Test suite in child processes (restart above 1500 MB) | peak 3.5 -> 2.1 GB, all 76 files pass | wall time 1805 -> 2380 s (+32%) | opt-out: `JDYN_TEST_RECYCLE_MB=0` |

B13/B14 (estimation end to end) and perfect-foresight solves call the generated functions in the same way as B11; with the rejected
compile options off they are unaffected by construction, and the two accepted changes touch nothing in the numerical code.

## The switch (removed)

The first version had `JDyn.set_performance_mode!(:default | :efficient)` / env `JDYN_PERFORMANCE_MODE`, where `:efficient` ran a
full GC and released the solver caches after every `dynare()`. Measured, it saved ~1% (759 vs 767 MB over 30 models) for +17 s per
32 models, so on Jacob's grid (little gain at a real cost) it was removed (2 Dec). What remains: the two free defaults above, and
`JDyn.release!()` (forget the current workspace and the caches, collect, trim) for explicit use in long loops. Results are
unaffected (nothing numerical is touched). The acceptance workers now restart above 1.5 GB resident (`MAX_RSS_GB`, was 2.0).

Recommendation: a single opt-in switch is enough, plus harness changes. The gain is concentrated in long-lived many-model
processes (suite, sweep workers); for an ordinary session the default is already as small as the compiled code allows.
Compiled code is never freed by Julia, so the only way to bound a process that must touch every feature is to recycle it: the test
runner now does (above 1500 MB between files), and the sweep driver already does at 2.0 GB between tests.

## Results of this branch

* Full suite, default workload, new runner: all passed; peak (largest child) 2100 MB, was 3481 MB; wall 2380 s, was 1805 s.
  One process with `JDYN_TEST_RECYCLE_MB=0`: end of suite 2.8 GB (was 3.7), peak 3.4 GB (was 3.9 with the profiling script).
* Full acceptance sweep, one worker, `JDYN_ACCEPT_RNG=octave`: compared with /home/claude/accept_rf2_full there are no lost matches
  (426 vs 366 matches: main has moved on since that sweep). Worker RSS sampled every 3 s: median 1.0 GB, p90 1.46, p99 1.87, maximum 2.78
  GB (a single heavy test after a recycle check; the driver restarts the worker above 2.0 GB only between tests).
  Lowering `MAX_RSS_GB` in test/acceptance/accept_jdyn.py to 1.5 would bound it further; not applied, so the sweep above tests exactly this commit.

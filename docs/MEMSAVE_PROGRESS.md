# Memory-saving work: progress log (branch memsave)

Machine: 2 cores, 8 GB, shared cgroup. Julia 1.12.7. All numbers MB unless stated; fresh process per row.
(The machine restarted once at 08:51; /usr/bin/time is not installed, so peaks come from /tmp/mem/peak.py: ru_maxrss of the child plus a 5 s VmRSS sample.)

## Step 1: baseline measurements (main 1220d4d)

| scenario (fresh process) | RSS | live (after GC.gc(true)) | wall |
|---|---|---|---|
| after `using JDyn` | 527-530 | 32 | 0.4-1.8 s |
| + first dynare(), example1 (stoch_simul) | 685 | 38 | 12.4 s (second call 0.42 s) |
| + first dynare(), nk_baseline | 702 | 40 | 11.4 s |
| + first dynare(), tests/fs2000 (estimation) | 776 | 54 | 27.5 s |
| + fs2000 mode (csminwel) | 685 (peak 725) | 38 | 11.5 s |
| + fs2000 mode + 2x4000 RWMH | 677 (peak 702) | 40 | 15.9 s |
| + SW 2007 stoch_simul | 628 | 38 | 7.7 s |

About 530 MB of the baseline is the package image (file-backed RssFile ~300 MB, anon ~230 MB): not model-dependent.
A single model costs 100-250 MB of RSS (compiled code), live data only 6-22 MB.

Growth per additional *different* model (30 stoch_simul models from tests/, one process, no GC between):
RSS 527 -> 835 MB (peak 856), live 32 -> 59 MB; about 10 MB/model, concentrated in the first few (+105, +85, +30, +60 MB).
Full table: /tmp/mem/base_loop.log.

Test suite (default workload, one process): peak RSS 3481 MB (ru_maxrss), 30 min wall, all passed. Reproduces the 3.2-3.4 GB kills.

## Step 2: where the memory goes (findings)

- Suite profile (per-file RSS, /tmp/mem/suite_prof_base.log): RSS grows 0.9 GB (after test_matlab) to 3.7 GB (end); `Base.gc_live_bytes()` after
  GC.gc(true) grows only 89 -> 1070 MB; peak 3.9 GB (transient +1.2 GB inside test_parity5.jl, a particle-filter/estimation file; alone it peaks at 1.7 GB).
  RssAnon is 90% of RSS at the end (RssFile ~400 MB = the package image). So 2/3 of the footprint is not live Julia data: JIT'd machine code, LLVM
  and malloc arenas freed by the GC but kept by glibc.
- Generated model code is NOT the dominant cost. Fixed per-model cost is small (+100-250 MB for the first model of a kind, ~10 MB for each further
  small one). Most growth is JDyn's own code compiled on first use of each feature (OBC, plots, identification, estimation, MCMC).
- `Model` / `ModelFunctions` fields are abstract (`::Function`), so JDyn code is not specialised per model: 12 different models add ~300
  specialisations to 3900 (assign_brace, ModelFunctions ctor, Figure/Panel ctors, steady trust-region solvers taking the residual function as an argument).
- LEAK found: `_PF_HOST_WS = WeakKeyDict` mapped host -> workspace, but the workspace reaches the host, so a strong value kept the key (and the whole
  workspace: model, generated module, results) alive forever. Fixed with a WeakRef value. Verified: old workspace collected after the next dynare().
- Compile options in the generated module (`@compiler_options`), 30-model loop, RSS 831 MB baseline: min0 (optimize=0 compile=min infer=false) 799 MB,
  mininf 801, o0 836. B11 loglik 3.1 -> 3.7 ms (+20%) for min0, bit-identical. Rejected: ~1 MB/model gain at +20% on the hot path.
- glibc malloc_trim: RssAnon 547 -> 475 MB after the 30-model loop (-72 MB, 9%); in the suite (trim + GC.gc(true) after each file) end-of-suite RSS 3.73 -> 3.06 GB.
  malloc_trim alone at the end of each model costs nothing measurable (loop 54.3 s vs 55.4 s); GC.gc() + trim adds 17 s per 32 models and no further RSS.
- Peak (ru_maxrss) is set by transient compile/alloc spikes of single files (test_parity5: 3.95 GB with or without the trim), not by retention.

## Step 3: changes, suite, sweep
See docs/MEMSAVE.md for the tables. Commits: leak fix (9c3bddb), performance mode + release! + trim (95431ae), WeakRef box fix + runtests recycling (4be46e7, 21ee5b1), README.
Suite (default workload, new runner): all passed, peak 2100 MB (was 3481), 2380 s (was 1805). Sweep: no lost matches vs accept_rf2_full; worker max 2784 MB, p99 1867.

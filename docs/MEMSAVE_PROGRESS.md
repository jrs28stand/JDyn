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

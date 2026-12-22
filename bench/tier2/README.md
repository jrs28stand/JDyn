# Tier-2 timing of JDyn

JDyn's engine for pydyn's tier-2 harness (pydyn checkout: `bench/tier2.py`; its helpers are imported from there, nothing is copied
or modified). Same 40 curated files (`results/tier2-2026-12-09/selection.json`), same protocol: one fresh process per file and
engine; cold = first `dynare` call, warm = repeats in the same process (5 if cold <= 60 s, else 2; the median is reported);
each call split into the preprocessor and the rest; single-threaded (`JULIA_NUM_THREADS`, OMP, OpenBLAS, MKL = 1); idle-machine
guard (1-min load average <= 0.6; `--ignore-load` overrides); resumable.

Engines: `jdyn` = default user path (default arithmetic, Dynare's bugs corrected); `jdyn-octave` = Octave mode
(`JDYN_OCTAVE_EXACT=1`) with Dynare's bugs reproduced, the acceptance standard; `jdyn-nocache` = the default path with
`JDYN_MODEL_CACHE=0`, so that every run builds its model afresh, as after an edit of the model block. pydyn keeps
compiled models as well (a cache on disk, emptied for its cold runs), so its warm times compare with `jdyn`, not with this one.

Files: `tier2_jdyn.py` (driver: `prepare`, `run`, `report`), `t2_worker.jl` (in-process timing, one JSON per file),
`run_overnight.sh` (entry point). The preprocessor split uses a timing hook in `JDynCore/src/model.jl`
(`_PP_TIMER`, negative = off = default; results are unaffected).

## Overnight

    cd /home/claude/work/jdyn-tier2          # or the main checkout
    setsid nohup bench/tier2/run_overnight.sh /home/claude/tier2-jdyn-2026-12-17 > /tmp/t2-jdyn.log 2>&1 &

That runs `prepare` (loads JDyn once, untimed, so a precompile cannot land in a timing: about 9 min after a source change, seconds
otherwise), then `run` for the three engines (file by file), then `report`. Needs an idle machine: the main
session's suites and sweeps must be finished (otherwise the run stops at once with the load message; `IGNORE_LOAD=1` overrides).
Environment is set by the driver (PATH to /root/jl/env/bin, `DYNARE_PREPROCESSOR`, `JDYN_REF`, `JULIA_HEAP_SIZE_HINT=1500M`,
`JULIA_PKG_SERVER=""`, `GKSwstype=100`; Dynare source `/root/ref/dynare-7.2`, reference store `/home/claude/accept_ref/accept_ref`).
Step by step: `python3 bench/tier2/tier2_jdyn.py {prepare | run --out DIR [--engines ...] [--only SUBSTR ...] [--rng octave|julia] | report --out DIR}`.

## Duration

About 1 h per engine, 3 to 3.5 h for the three (estimate: per file 5 s load + cold call (JDyn's acceptance `first_s` plus about 15 s of
JIT in a fresh process, measured in the smoke test) + 5 (or 2) warm calls at the acceptance `second_s`, summed over the 40 files:
55 min per engine). Long files: ep/hybrid/rs (cold ~3 min, 2 warm), walsh (~2 min), ep/zeroshocks/rstrue (~1.5 min each call).
Per-file timeout 3600 s (`--timeout`).

## Resume after a restart

Run the same command again. Finished files (`<out>/<engine>/<id>.json`) are skipped; the file that was running restarts from
scratch (its scratch folder is under /var/tmp/t2j_*, removed on completion; stale ones may be deleted). Delete a json to re-time
that file. Check progress: `tail /tmp/t2-jdyn.log`, or `find <out> -name '*.json' | wc -l` (120 when complete, besides selection.json).

## Report

`<out>/report.md` (regenerate any time: `python3 bench/tier2/tier2_jdyn.py report --out <out>`): per file Octave cold/warm (pydyn's
9 Dec timings, reused, not re-timed), JDyn load / cold / warm, warm ratios Octave/JDyn, preprocessor share, pydyn's ratios from
`results/tier2-2026-12-16b` (its latest; `--pydyn-dir` to change) on the same path, JDyn/pydyn ratio, and a FLAG where JDyn's warm
ratio is below half of pydyn's (likely avoidable cost). Geometric means as pydyn reports them (over all 40 files for pydyn; over
the files with a number for JDyn).

## Differences from pydyn's protocol

- Octave is not re-timed (Jacob's decision); its 9 Dec numbers are compared with JDyn timed on today's machine state.
- A Julia cold call includes JIT compilation (the package image holds a precompile workload); `load` (process start to
  `using JDyn`) is reported separately, as pydyn's `import_s`. No sysimage, no warm-up call before the cold call.
- Files JDyn refuses (not-ported toolboxes) get status `refused` and no ratio.
- Both variants draw Octave's random numbers (`random`, `particle_rng`, `mcmc_rng` = `:octave`, as the acceptance worker), by
  default since 22 Dec: with JDyn's own streams `ep/hybrid/rs`, `ep/zeroshocks/rstrue` and
  `occbin/model_irrcap_twoconstraints/dynrbc` stop on their own checks. `run --rng julia` gives the old behaviour (pydyn's timing
  runs do not replay Octave's numbers, so times of files that draw many numbers are not strictly like for like). Each result json
  records `rng`.
- Preprocessor time = time in `run_preprocessor` (the preprocessor run plus JDyn's sidecar/MATLAB-output preparation). A few
  features call the preprocessor from elsewhere (bytecode, `onlymacro`); that time lands in "compute".

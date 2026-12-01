#!/bin/bash
# bench.sh LABEL WORKLOAD CASE... : run each case in a fresh process against the stacked depot (needs JDyn already precompiled for that workload)
source /home/claude/work/jdyn-build/tools/perf/env.sh
cd /home/claude/work/jdyn-build
export JULIA_DEPOT_PATH=${DEPOT:-/root/jl/perfdepot} TIMEIT_LOG=/home/claude/work/jdyn-build/tools/perf/timings2.log
label=$1; export JDYN_PRECOMPILE_WORKLOAD=$2; shift 2
for c in "$@"; do
  python3 tools/perf/timeit.py "$label/$c" nice julia --project=${PROJ:-.} tools/perf/case.jl $c 2>&1 | grep -E "^CASE|rc=|rror"
done

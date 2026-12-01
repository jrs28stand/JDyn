#!/bin/bash
# pc.sh LABEL WORKLOAD : delete JDyn's cache in the perf depot, precompile it, record time/RSS.  Run in the clone.
source /home/claude/work/jdyn-build/tools/perf/env.sh
export JULIA_DEPOT_PATH=${DEPOT:-/root/jl/perfdepot} TIMEIT_LOG=/home/claude/work/jdyn-build/tools/perf/timings3.log
rm -rf $JULIA_DEPOT_PATH/compiled/v1.12/JDyn $JULIA_DEPOT_PATH/compiled/v1.12/JDynPlotsExt
cd ${PROJ:-/home/claude/work/jdyn-build}
JDYN_PRECOMPILE_WORKLOAD=$2 python3 /home/claude/work/jdyn-build/tools/perf/timeit.py "$1 precompile workload=$2" nice julia --project=. -e 'using Pkg; Pkg.precompile()' 2>&1 | sed 's/\x1b\[[0-9;]*[a-zA-Z]//g' | grep -E "JDyn$|rc=|workload failed|rror"

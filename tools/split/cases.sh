#!/bin/bash
# cases.sh LABEL PROJECT WORKLOAD CASE... : first-call cases (tools/perf/case.jl) in fresh processes against the stacked depot
export PATH=/root/jl/env/bin:$PATH JULIA_PKG_SERVER="" DYNARE_PREPROCESSOR=/root/ref/pp-standalone/src/dynare-preprocessor JDYN_REF=/home/claude/work/pydyn-latest/reference GKSwstype=100
export JULIA_DEPOT_PATH=/tmp/split_depot:/root/.julia
label=$1; proj=$2; export JDYN_PRECOMPILE_WORKLOAD=$3; shift 3
for c in "$@"; do
  python3 /home/claude/work/jdyn-split/tools/perf/timeit.py "$label/$c" nice julia --project=$proj /home/claude/work/jdyn-split/tools/perf/case.jl $c 2>&1 | grep -E "^CASE|rc=|rror"
done

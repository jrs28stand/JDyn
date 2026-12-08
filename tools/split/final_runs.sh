#!/bin/bash
# final_runs.sh : the before/after table. Monolith = /tmp/mono (git archive of main f334cac), split = this clone.
export PATH=/root/jl/env/bin:$PATH JULIA_PKG_SERVER="" DYNARE_PREPROCESSOR=/root/ref/pp-standalone/src/dynare-preprocessor JDYN_REF=/home/claude/work/pydyn-latest/reference GKSwstype=100
export JULIA_DEPOT_PATH=/tmp/split_depot:/root/.julia TIMEIT_LOG=/tmp/timeit.log
T=/home/claude/work/jdyn-split/tools/split
cd /home/claude/work/jdyn-split
run() { # label project workload [env...]
  local label=$1 proj=$2 wl=$3; shift 3
  rm -rf /tmp/split_depot/compiled/v1.12/JDyn*
  env "$@" python3 $T/pcmeasure.py "$label" $proj $wl 2>&1 | grep -v "^  24 dep\|^Precompiling\|dependenc"
}
run "mono none" /tmp/mono none A=1
run "split none" . none A=1
$T/cases.sh "split none" . none load w_o1 fs_est
run "mono order1" /tmp/mono order1 A=1
$T/cases.sh "mono order1" /tmp/mono order1 load w_o1 fs_o1 fs_est
run "split order1" . order1 A=1
$T/cases.sh "split order1" . order1 load w_o1 fs_o1 fs_est
run "mono estimation +heap hint 1500M" /tmp/mono estimation JULIA_HEAP_SIZE_HINT=1500M
run "split estimation" . estimation A=1
$T/cases.sh "split estimation" . estimation load w_o1 fs_o1 fs_est
echo ALLDONE

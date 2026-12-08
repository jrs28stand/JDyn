#!/bin/bash
# baseline.sh : precompile the monolith (main layout) at order1 then estimation, fresh JDyn cache each time
export PATH=/root/jl/env/bin:$PATH JULIA_PKG_SERVER="" DYNARE_PREPROCESSOR=/root/ref/pp-standalone/src/dynare-preprocessor JDYN_REF=/home/claude/work/pydyn-latest/reference GKSwstype=100
export JULIA_DEPOT_PATH=/tmp/split_depot:/root/.julia
cd /home/claude/work/jdyn-split
for wl in order1 estimation; do
  rm -rf /tmp/split_depot/compiled/v1.12/JDyn*
  python3 tools/split/pcmeasure.py "monolith $wl" . $wl
done

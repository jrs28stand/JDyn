#!/bin/bash
# References for test/test_dynare_functions.jl: runs each .mod file with Dynare 7.2 under Octave and saves the named variables.
#   test/ref_funcs/make_refs.sh [NAME ...]
source "${JL:-/root/jl}/env.sh"
S=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d); cp "$S"/*.mod "$S"/*.inc "$S"/fdat.mat "$S"/find_c.m "$W"; cd "$W"
declare -A V=( [simult_fn]="s1 s1b s2 s2p s2d s3p s3 s0 hptrend hpcycle hptrend6" [simult_log]="o0 o1 l1 l2 o2 kk o3 o4 irfn o5"
               [forecast_fn]="fs fsm fsu fsm2 CheckCO minns mA mB mC mD CheckCO1 minns1 dA vn vid" [ramsey_fn]="v1u v1z v1s haspov M1 M2 M3 M4" [pfproblem_fn]="res" )
for n in ${@:-simult_fn simult_log forecast_fn ramsey_fn pfproblem_fn}; do
  printf "addpath %s/matlab\ndynare %s nolog noclearall\nsave('-v7', '%s/%s_ref.mat', %s);\n" "$DYNARE_SRC" "$n" "$S" "$n" "$(for v in ${V[$n]}; do printf "'%s'," $v; done | sed 's/,$//')" > "run_$n.m"
  GLIBC_TUNABLES=glibc.rtld.execstack=2 octave --no-gui --quiet "run_$n.m" > "$n.log" 2>&1 || { echo "$n failed ($W/$n.log)"; tail -20 "$n.log"; }
done

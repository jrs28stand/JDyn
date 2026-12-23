#!/bin/bash
# Everything between "the code is final" and "merge": make the install-time compile lists again, build, acceptance check, test suite.
#   tools/setup/release_check.sh WORKDIR        about 6 hours on 2 cores; resumable: a finished stage leaves WORKDIR/<stage>.done
# Stages: trace, lists (commits them), build, held_out, sweep, suite. WORKDIR/progress has one line per stage; the last one is ALL-DONE.
source "${JL:-/root/jl}/env.sh"
W=$(realpath -m "$1"); mkdir -p "$W"; cd "$(dirname "$0")/../.."; P=tools/precompile
say() { echo "$(date +%H:%M) $*" >> "$W/progress"; }
stage() { [ -f "$W/$1.done" ] && return 0; say "$1 starts"; if "_$1" >> "$W/$1.log" 2>&1; then touch "$W/$1.done"; say "$1 done"; else say "$1 FAILED (see $W/$1.log)"; exit 1; fi; }
_build_level() { JULIA_NUM_PRECOMPILE_TASKS=1 JDYN_PRECOMPILE_WORKLOAD=$1 julia --project=. -e 'using Pkg; Pkg.precompile(); using JDyn'; }
# this clone's images (the level they were built with is not something Julia checks); other clones keep theirs
_forget() { julia --project=. -e 'for n in ("JDyn", "JDynWarm", "JDynCore", "JDynStart"); p = Base.compilecache_path(Base.identify_package(n)); p === nothing || foreach(e -> rm(replace(p, r"\.ji$" => e); force=true), (".ji", ".so")); end'; }
_trace() {
  _forget
  _build_level order1 || return 1
  export JDYN_PRECOMPILE_WORKLOAD=order1 PROBE_ONCE=1
  python3 bench/tier2/cold_probe.py "$W/first" $(cat $P/corpus_first.txt) && python3 bench/tier2/cold_probe.py "$W/corpus" $(cat $P/corpus.txt) &&
  python3 bench/tier2/cold_probe.py "$W/corpus" --engine jdyn-octave $(cat $P/corpus_octave.txt)
}
_lists() {
  python3 $P/select.py "$W/raw" "$W/first" "$W/corpus" && julia --project=. $P/encode.jl "$W/raw" . &&
  git add -A src JDynWarm JDynStart && git commit -m "Install-time compile lists made again"
}
_build() { _forget; _build_level estimation; }
_held_out() { python3 bench/tier2/cold_probe.py "$W/check" $(cat $P/held_out.txt); python3 bench/tier2/cold_report.py "$W/check/jdyn"; }
_sweep() { JDYN_CHECK_OPTIONS=1 tools/setup/sweep.sh "$W/sweep"; grep -q SWEEP-DONE "$W/sweep/sweep.log"; }
_suite() { tools/setup/suite.sh "$W/suite"; cat "$W"/suite/done/*; [ -f "$W/suite/ALLDONE" ]; }
unset JDYN_PRECOMPILE_WORKLOAD
for s in trace lists build held_out sweep suite; do ( stage $s ) || exit 1; done
say ALL-DONE

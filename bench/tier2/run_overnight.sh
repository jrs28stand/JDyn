#!/bin/bash
# One command: precompile (untimed), time both JDyn variants over pydyn's 40 curated files, write the report.
# Resumable: re-running skips every <engine>/<id>.json that exists.   Usage: bench/tier2/run_overnight.sh [OUT_DIR]
#   IGNORE_LOAD=1  run although the load average is above 0.6 (timings then not protocol-grade)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-/home/claude/tier2-jdyn-2026-12-17}"
mkdir -p "$OUT"
FLAGS=""; [ "${IGNORE_LOAD:-0}" = "1" ] && FLAGS="--ignore-load"
python3 "$HERE/tier2_jdyn.py" prepare || exit 1
python3 "$HERE/tier2_jdyn.py" run --out "$OUT" --engines jdyn jdyn-octave $FLAGS
rc=$?
python3 "$HERE/tier2_jdyn.py" report --out "$OUT" > /dev/null
echo "run rc=$rc; report: $OUT/report.md"
exit $rc

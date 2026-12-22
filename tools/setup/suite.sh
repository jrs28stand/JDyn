#!/bin/bash
# The full test suite in chunks of 6 files, resumable: a finished chunk leaves OUTDIR/done/<k> ("exit-code files") and is skipped
# when the script is started again.   tools/setup/suite.sh OUTDIR [test files]     OUTDIR/ALLDONE marks the end.
source "${JL:-/root/jl}/env.sh"
OUT=$(realpath -m "$1"); shift; mkdir -p "$OUT/done" "$OUT/logs"
cd "$(dirname "$0")/../.."
if [ ! -f "$OUT/files" ]; then [ $# -gt 0 ] && echo "$@" > "$OUT/files" || (cd test && ls test_*.jl) > "$OUT/files"; fi
i=0
xargs -n 6 < "$OUT/files" | while read -r chunk; do
  i=$((i+1)); [ -f "$OUT/done/$i" ] && continue
  nice julia --project=. test/runtests.jl $chunk > "$OUT/logs/$i.log" 2>&1 < /dev/null
  echo "$? $chunk" > "$OUT/done/$i"
done
git checkout -q -- test/ref_parity
touch "$OUT/ALLDONE"

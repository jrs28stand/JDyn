#!/bin/bash
# Acceptance sweep of this checkout, resumable: finished tests are skipped when it is started again.
#   tools/setup/sweep.sh OUTDIR [runner arguments, e.g. --ids ID ...]
# Writes OUTDIR/sweep.log (last line SWEEP-DONE) and OUTDIR/report.md. Testing standard: Octave mode, Dynare's bugs reproduced,
# Octave's random numbers. PYDYN_ACCEPT_REF_REPLAY (env.sh) must reach the comparator: without it the ten tests that replay
# recorded prior draws are compared with the wrong references and look wrong.
source "${JL:-/root/jl}/env.sh"
OUT=$(realpath -m "$1"); shift; mkdir -p "$OUT"
cd "$(dirname "$0")/../.."
: "${PYDYN_ACCEPT_REF_REPLAY:?not set: source env.sh}"
export JDYN_ACCEPT_RNG=octave
export ACCEPT_TAG=${ACCEPT_TAG:-accj_$(basename "$OUT")_$(printf %s "$OUT" | cksum | cut -d" " -f1)}          # own work folder and worker: two sweeps with one tag answer each other's requests
git log -1 --format='sweep of %h' >> "$OUT/sweep.log"
nice python3 test/acceptance/accept_jdyn.py --out "$OUT" --ref "$PYDYN_ACCEPT_REF" --jobs 1 "$@" >> "$OUT/sweep.log" 2>&1
python3 "$PYDYN_ACCEPT_TOOLS/accept_compare.py" "$OUT" --ref "$PYDYN_ACCEPT_REF" --known "$PYDYN_ACCEPT_TOOLS/accept_known.json" \
  --include-heterogeneity --name jdyn --scope test/acceptance/accept_scope_jdyn.json --report "$OUT/report.md" > "$OUT/compare.log" 2>&1
git checkout -q -- test/ref_parity
tail -2 "$OUT/compare.log" >> "$OUT/sweep.log"; echo SWEEP-DONE >> "$OUT/sweep.log"

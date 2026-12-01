# Classification of acceptance failures (branch `classify`, from main 525410d)

Input note: /home/claude/accept_acc2 does not exist; the newest full sweep present is /home/claude/accept_accfix (723 files, 2026-11-25).
Copied to /home/claude/accept_classify; the 205 files with status refused/error/timeout (ids in /tmp/mplot/rerun_ids.txt) are being re-run
on current main with `ACCEPT_TAG=classify accept_jdyn.py --jobs 1 --force --ids ...` (log accept_classify/sweep.log, pid file there).
Do not use run_sweep.sh (it pkills other agents' workers).
Next: wait for the re-run; run comparator (--scope test/acceptance/accept_scope_jdyn.json); classify; write docs/REFUSALS.md.

## Status (08:55)
Re-run done (accept_classify; 5 files that died of OOM re-run once more: 3 MCMC Trend_* files OOM again at 4.6-6.2 GB RSS -> class O; pac/trend-component-9/example1 -> ok; NKM_non_restrict_state_space -> refused).
Comparator command:
  python3 /home/claude/work/pydyn-rl/tools/accept_compare.py /home/claude/accept_classify --ref /home/claude/accept_ref/accept_ref --known /home/claude/work/pydyn-rl/tools/accept_known.json --name jdyn --scope test/acceptance/accept_scope_jdyn.json --report R --verdicts V
BEFORE (current scope file): match 288, partial 144, refused 88, wrong 145, port-error 31, excluded 49, dynare-failed 61, xfail 28, no-comparison 12 (compared set 797). The scope file has 18 stale `now-runs` ids.
Refused+port-error (119) with messages: /tmp/mplot/nonmatch.tsv (regenerate from verdicts). Next: read .mod files to confirm classes, write docs/REFUSALS.md, update scope file, re-compare.

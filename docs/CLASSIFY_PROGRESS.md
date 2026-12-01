# Classification of acceptance failures (branch `classify`, from main 525410d)

Input note: /home/claude/accept_acc2 does not exist; the newest full sweep present is /home/claude/accept_accfix (723 files, 2026-11-25).
Copied to /home/claude/accept_classify; the 205 files with status refused/error/timeout (ids in /tmp/mplot/rerun_ids.txt) are being re-run
on current main with `ACCEPT_TAG=classify accept_jdyn.py --jobs 1 --force --ids ...` (log accept_classify/sweep.log, pid file there).
Do not use run_sweep.sh (it pkills other agents' workers).
Next: wait for the re-run; run comparator (--scope test/acceptance/accept_scope_jdyn.json); classify; write docs/REFUSALS.md.

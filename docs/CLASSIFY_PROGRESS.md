# Classification of acceptance failures (branch `classify`, from main 525410d)

Input note: /home/claude/accept_acc2 does not exist; the newest full sweep present is /home/claude/accept_accfix (723 files, 2026-11-25).
Copied to /home/claude/accept_classify; the 205 files with status refused/error/timeout (ids in /tmp/mplot/rerun_ids.txt) are being re-run
on current main with `ACCEPT_TAG=classify accept_jdyn.py --jobs 1 --force --ids ...` (log accept_classify/sweep.log, pid file there).
Do not use run_sweep.sh (it pkills other agents' workers).


## Status (08:55)
Re-run done (accept_classify; 5 files that died of OOM re-run once more: 3 MCMC Trend_* files OOM again at 4.6-6.2 GB RSS -> class O; pac/trend-component-9/example1 -> ok; NKM_non_restrict_state_space -> refused).
Comparator command:
  python3 /home/claude/work/pydyn-rl/tools/accept_compare.py /home/claude/accept_classify --ref /home/claude/accept_ref/accept_ref --known /home/claude/work/pydyn-rl/tools/accept_known.json --name jdyn --scope test/acceptance/accept_scope_jdyn.json --report R --verdicts V
BEFORE (current scope file): match 288, partial 144, refused 88, wrong 145, port-error 31, excluded 49, dynare-failed 61, xfail 28, no-comparison 12 (compared set 797). The scope file has 18 stale `now-runs` ids.
Refused+port-error (119) with messages: /tmp/mplot/nonmatch.tsv (regenerate from verdicts). Next: read .mod files to confirm classes, write docs/REFUSALS.md, update scope file, re-compare.

## Status (09:30)
Found: accept_accfix (base of the sweep) predates f40e8d3 (acc2 merge); the wrong (145) and partial (144) files are being re-run too
(sweep5.log wrong: done; sweep6.log partial: running). Harness artefacts fixed by re-running with the producing file: algo3/4/H1/H2/H3 (gen_data
makes data_algo.mat; now ok), dennis_1_estim (still refused: genuine).
Memory group (single files > 4.6 GB RSS, dmesg-confirmed): observation_trends_and_prefiltering/MCMC/{Trend_prefilter_MC,Trend_prefilter_first_obs_MC,
Trend_loglin_no_prefilt_first_obs_MC}; to re-run alone at the end with peak RSS sampling.
T classes decided: ms-sbvar/* (10), bvar_a_la_sims/bvar_standalone, method_of_moments AnScho (7; other MoM files are `wrong`: JDyn skips the statement), kalman_skewed (2).
Next: compare after partial re-run, classify wrong, memory re-run, write docs/REFUSALS.md + scope file.

## Status (10:00)
Session restarted at 09:46; partial re-run (sweep6) completed. Totals after re-running refused/error, wrong and partial files (before the scope update, incl. 50 harness artefacts):
match 308, partial 85, wrong 157, refused 102, port-error 44, excluded 49 (/tmp/mplot/before2.md). Re-running single files of an entry without the producing file
creates artefacts (arima/*, algo1/2/4a/4b, pac|var-expectations substitution, dsge-var, model-inversion/nk-2): the 50 ids of those entries are re-run in full (sweep7.log,
ids /tmp/mplot/entry_ids.txt). Then: final compare -> nonmatch tsv -> classify -> memory re-run (3 MCMC Trend files, sample peak RSS) -> docs/REFUSALS.md + scope file -> re-compare -> push.

## Final status (10:25)
- Memory re-run done: the three MCMC Trend files die alone at 4.6-5.5 GB (cgroup OOM): JDyn memory finding, in REFUSALS.md.
- Scope file updated (18 stale now-runs ids removed, 5 T entries added). Comparator after: refused 66 (90), excluded 73 (49), compared 773 (797).
- docs/REFUSALS.md written (classes T 25, F 84, F-bug 18, D 2, O 1, memory 3 = 133).
- Branch `classify` pushed.

# Parity5 progress (branch parity5, from main f6589f5; spec pydyn cbaaf42)

Workflow: JDYN_PRECOMPILE_WORKLOAD=none and a Revise session (a FIFO-fed server: /home/claude/p5/server.jl, `run.sh file.jl`);
Revise applied src edits without restarts (worked).
Baseline full suite: run in a pristine worktree /home/claude/work/jdyn-p5base (f6589f5), log /home/claude/p5/baseline.log.
Item 4 (scope file) was dropped by the coordinator: do not edit test/acceptance/accept_scope_jdyn.json.

## Item 1: estimation options (done, validated against Octave numbers from pydyn's tests; test/test_parity5.jl)
- conditional_likelihood: new (`_conditional_likelihood`, dsge_conditional_likelihood_1.m); Laplace 1172.75469599273 (Octave) matched.
- fast_kalman_filter: was accepted and ignored; now `kalman_filter_fast` (Chandrasekhar); Laplace 909.219367821956 (Octave) matched,
  the standard filter 909.219367804493. Conflicts (kalman_algo, heteroskedastic_filter) raise as Dynare. Diffuse periods -> info 55.
- selected_variables_only, restrict_var_list/restrict_columns, fuu, data() default start date, order-2 particle estimation
  under dynare() (needs random=:octave to compare; 497.833067201875 matched to 7e-10): already equal to pydyn.

## Item 2: pydyn's det-fixes (3c5b719) (done, validated; test/test_parity5.jl "det fixes")
- smoother reading .m data files: JDyn's smoother already goes through `load_data` -> the interpreter (log transforms honoured); tested.
- `resol` did not exist as a MATLAB-callable function in JDyn: new builtin `resol` (src/pf_functions.jl): first-order rules at the params of the
  given M_, steady state evaluated there (dr.ys at the new parameters also under loglinear), info 3 on Blanchard-Kahn failure; order > 1 refused.
- forecast / conditional_forecast through dynare() used Julia's default RNG when no `rng` was passed (not the workspace stream): fixed
  (`dynare_rng(ws)`); order-2 forecasts (with and without varexo_det) now equal Octave's (HPDinf/HPDsup, 1000 and 50000 draws; test refs
  test/ref_parity5/fc_order2.* and fc_varexo_det_o2.*, made here with Octave 8.4 + Dynare 7.2).

## Item 3: fix list items 1-5 (done except where noted; item 2 graphics skipped by brief)
- osr opt_algo 1 and 3: BFGS stand-ins (`_osr_bfgs`, warning), 7/8/9 were there. osr_obj_corr_algo_1 matches Octave; algo_3 `wrong`
  at 9e-7 (optimiser end point; as pydyn says). algo_9: the file's "Parameters should be identical" check fails (CMA-ES path; port-error as before).
- char matrices: `CharMat` (src/matlab/charmat.jl + hooks in values.jl): char/strvcat/deblank/strtrim/strmatch/cellstr/upper/lower/strcmp/
  isequal/repmat/transpose/flip, row indexing, assignment, vertical concatenation with blank padding. pydyn's Octave case set
  (test/ref_gaps/cases/pydyn_char*): 88 of 90 match, 2 refused (`c == 'a'`, `c + 1` on a char matrix: arithmetic on char matrices).
- `var_list_` (cell column, as the 7.2 driver writes it) set before every var-list statement.
- M_ partitions, observed_exo_names, varobs_id, consider_only_observed: already run in JDyn (partitioning/partitions and
  exogenous-observed-variables/preprocessor match; fs2000_with_weibull_prior partial on random-number fields only).
- Left: `conditional_variance_decomposition_ME` / `variance_decomposition_ME` (stoch_simul with measurement errors; needed by
  conditional_variance_decomposition/example1), initval_file(series=...) (sim_exo_lead_lag_initvalf), histval_file in perfect foresight
  (smoother2histval/fs2000_simul), posterior smoother with lagged initial state (kalman_initial_2_lag).

## Item 4: dropped by the coordinator (scope file untouched).

## Item 5: sweep
- Baseline full suite on f6589f5 (worktree /home/claude/work/jdyn-p5base): exit 0, all passed.
- Sweep at 017b5bb: worktree /home/claude/work/jdyn-p5sweep, output /home/claude/accept_parity5 (log sweep.log), started 07:07.
  Comparator: `python3 /home/claude/work/pydyn-rl/tools/accept_compare.py /home/claude/accept_parity5 --ref /home/claude/accept_ref/accept_ref --known /home/claude/work/pydyn-rl/tools/accept_known.json --scope /home/claude/work/jdyn-parity5/test/acceptance/accept_scope_jdyn.json --name jdyn --verdicts /home/claude/accept_parity5/_verdicts.json --report /home/claude/accept_parity5/report.md`

## Sweep OOM note
The box has a 7 GB cgroup: two sweep workers plus another sweep and an interactive Julia session were OOM-killed several times (dmesg).
The first run of the sweep (2 jobs, 07:07-07:59) was stopped; ids whose result says "worker process died (crash/OOM)" (algoH3, ep/rbc2,
moments/example1_hp_test, MCMC/Trend_prefilter_first_obs_MC, moments/fs2000_post_moments) were re-run with `--force`, and the rest
resumed with `--jobs 1`. Check `dmesg | grep -i "killed process"` against sweep.log before trusting a port-error.

## OOM-killed test ids (not counted as JDyn failures)

Single julia processes reached 1.7-6.2 GB resident on the shared 7 GB box (dmesg
"Memory cgroup out of memory"; the worker recycles at 2.5 GB only between tests).
Worker deaths seen in the parity5 sweep logs (/home/claude/accept_parity5*/sweep.log), time and
approximate peak anon-rss of the matching dmesg kill (dmesg also contains the other agents' kills):

| time | id | peak |
|---|---|---|
| 07:42 | kalman_filter_smoother/algoH3 | unknown (died at precompile; also fails on a missing data file) |
| 07:43 | ep/rbc2 | unknown (died at precompile) |
| 07:50 | moments/example1_hp_test | unknown (died at precompile) |
| 07:55 | moments/fs2000_post_moments | 1.85 GB |
| 07:51/08:06 | observation_trends_and_prefiltering/MCMC/Trend_prefilter_first_obs_MC | 3.7 GB |
| 08:13 | observation_trends_and_prefiltering/MCMC/Trend_prefilter_MC | 4.45 GB |
| 08:18 | observation_trends_and_prefiltering/MCMC/Trend_loglin_no_prefilt_first_obs_MC | 3.5 GB |

Later kills at 08:22 (4.6 GB), 08:40 (4.6 GB), 08:46 (6.2 GB) and 08:52 (4.8 GB) were not matched to ids in this
sweep and may belong to another agent. These ids are excluded from the sweep totals; the classification
agent re-runs them alone. None of them is in the parity5 test suite (test/test_parity5.jl).

## Final sweep (item 5)

- Commit swept: 017b5bb (worktree /home/claude/work/jdyn-p5sweep), `ACCEPT_TAG=parity5`, `--jobs 1`.
- Folders: /home/claude/accept_parity5 (full run, no Octave stream; 247 match) and
  /home/claude/accept_parity5_rng (the 179 random-dependent ids re-run with `JDYN_ACCEPT_RNG=octave`; the sweep has to be run
  with that variable set or random-dependent fields are skipped or compared against another stream).
- Comparator: `python3 /home/claude/work/pydyn-rl/tools/accept_compare.py <dir> --ref /home/claude/accept_ref/accept_ref --known /home/claude/work/pydyn-rl/tools/accept_known.json --scope /home/claude/work/jdyn-parity5/test/acceptance/accept_scope_jdyn.json --name jdyn --verdicts <dir>/_verdicts.json --report <dir>/report.md` (scope file unchanged).
- Result (accept_parity5_rng): match 333, partial 62, refused 91, wrong 159, port-error 49 (includes the OOM-killed ids above), excluded 51,
  dynare-failed 61, xfail 28, no-comparison 12 (846 tests). Earlier documented baseline (f40e8d3): match 351, wrong 155.
  The 18-file drop in match is mostly tests that now report differences at optimiser/random end points and OOM port-errors; not re-triaged.
- pydyn keeps no per-file verdict file, so the per-file diff against pydyn was approximated from docs/REFUSALS.md and docs/ACCEPTANCE.md;
  the list of JDyn non-matches not known to fail in pydyn is in /home/claude/p5/gap_list.json. Main classes: mh_recover (6), method_of_moments
  matched_moments_orig (7), compare_results_simulation `[oo_.dr,info,M_.params]=resol` (4 more resol forms), ms-sbvar and var-expectations/pac
  substitution (preprocessor), partial_information (4), pfwee homotopy/learnt_in (5). None fixed in this branch.
- Revise worked for edits to existing src files (applied at the next eval) but not for new files (charmat.jl) or new structs; those needed a restart.

## Final full suite

Fresh process, `JDYN_PRECOMPILE_WORKLOAD=none`, at 9e0326f: every test file passed except test_matlab.jl, whose
`as_matrix` helper did not know CharMat (my regression). Fixed in the helper (test/test_matlab.jl) and test_matlab.jl re-run alone: all testsets pass
(semantics 515, .mod 38, steady-state 23, review 89, corpus 315, ...). test_parity5.jl: 19 + 8 + 6 passing.

## Triage of the 32 files that matched in /home/claude/accept_classify and not in the parity5 sweep

main 525410d was merged into parity5 (32a9b95; only conflict: the ALL_TESTS list in test/runtests.jl). The 32 ids were re-run with
`--jobs 1`, JDYN_ACCEPT_RNG=octave, on the merged parity5 (/home/claude/accept_reg_p5) and on main 525410d (/home/claude/accept_reg_main;
the k-order library had to be copied into that worktree, it is an untracked build artifact).

- Sweep noise or fixed by the merge (16, match on both): tcm1-5, tcm9-12, vm1-3, vm5 (CompanionMatrix), model-inversion bk-1/bk-2 solow_ces,
  moments/example1_var_decomp.
- Identical on parity5 and main, hence not parity5 regressions (16):
  - solve_algo_12_14 purely_backward_{12,14,reference}, purely_forward_{12,14,reference}, deterministic_simulations Solow_no_varexo, rbc_det5,
    simul_ZLB_purely_forward: endo_simul differs by 1e-5 to 1e-4 (class pf, rtol 1e-6; the deterministic solver stops at its own tolerance).
  - stochastic_simulations fs2000_k_order_simul, pruning/fs2000_pruning: gamma_y has 6 cells where Dynare has 8.
  - model-inversion nk-1/invert, nk-2/invert: model_inversion on forward-looking models is not supported.
  - identification/as2007/as2007: estim_params_ assigned in the .mod file, only [] supported.
  - as2007_order_1_2_3, as2007_order3_no_stoch_simul: excluded or refused (orders 2 and 3; the scope file in jdyn-mplot lists them,
    the committed one does not).
- The same results come from a main checkout at b3ba286 (before the run_matlab driver commits), so they are older than the recent
  main changes; the classify run's "match" for them was not reproduced with the same reference store, comparator and scope file.
  Not fixed here (not trivial, not from parity5).

Main 1bc55e5 (classification branch: docs and scope file only, no src changes) was merged afterwards; the full suite (all passed) ran on 32a9b95, before that merge.
The classify agent's per-file "before" came from a store older than f40e8d3 and its sweeps may use different rng settings, so its 32 "regressions" are mostly not comparable.

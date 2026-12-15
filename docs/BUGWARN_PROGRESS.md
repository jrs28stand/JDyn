# Dynare 7.2 bug warnings (branch `bugwarn`)

Jacob's decision of 3 Dec 2026: a sharp warning wherever a run reaches a believed Dynare 7.2 bug.

## What was done

- `src/dynare_bugs.jl`: the registry (`DYNARE_BUGS`, one `DynareBug` per bug: id, title, what Dynare does, what JDyn does, Dynare files, evidence) and
  `dynare_bug(id, replicate::Bool) -> Bool`, which returns `replicate` and logs one `@warn` per bug and run (`_group = :dynare_bug`,
  `_id = :dynare-bug-<id>`, keyword `dynare_bug = "<id>"`). The set of warned ids is reset at the start of every `dynare()` run
  (`reset_dynare_bug_warnings!()`); outside `dynare()` (plain `smooth`, `forecast`, ...) it warns once per process.
- Every `replicate_dynare_bugs` branch calls it inside the condition that makes the two paths differ (e.g. `nspred > 1 && nx > 1` for the
  order-2 welfare, a rounded epilogue value that differs from the exact one, a one-draw file in the posterior mean).
  The warning appears with the flag on or off (the text says which behaviour is active and how to get the other).
- README: the old list "Dynare bugs JDyn corrects" became the section "Dynare 7.2 bugs" with one anchored subsection per id
  (`README.md#dynare-bug-<id>`), generated from the registry by `JDyn.dynare_bugs_markdown()`; `test/test_dynare_bugs.jl` checks the README holds exactly that text.
- `test/test_dynare_bugs.jl` (in ALL_TESTS): registry completeness (src scan), helper, and three real cases (filter_initial_state with the diffuse filter,
  epilogue rounding, order-2 welfare in `dynare()` runs: once per run, again on a new run, not with one shock).
- No numerical change: every edit keeps the original value of the flag in the branch (selected values computed as before).

## Bugs registered (17); ids pydyn does not have are marked JDyn-only
- `smoother-multivariate-diffuse`: Multivariate diffuse smoother drops terms of the backward recursion
- `smoother-univariate-uncertainty`: Univariate diffuse smoother: wrong smoothed state uncertainty
- `filter-initial-state`: filter_initial_state: period-0 state centred on T a (and T applied twice with the diffuse filter)
- `forecast-hpd-bands-trend` (JDyn-only): forecast after estimation: HPD bands lack the trend / data mean
- `forecast-prefilter-var-list` (JDyn-only): forecast with prefilter: steady state taken at a position in var_list
- `epilogue-six-decimal-rounding` (JDyn-only): epilogue block: results rounded to 6 decimals
- `planner-objective-order2-wyu-kron` (renamed in r2; was `korder-welfare-index-order`): evaluate_planner_objective at order 2: Wyu uses kron(u, y) where kron(y, u) is meant
- `mh-posterior-mean-variance`: GetPosteriorMeanVariance: a one-draw file corrupts the posterior mean
- `mh-recover-function-evals`: mh_recover: acceptance ratio stored as FunctionEvalPerIteration
- `simpsa-contraction`: simpsa: multiple contraction recomputes the costs of vertices 2:NDIM only
- `posterior-smoother-auxiliary-loglinear` (JDyn-only): posterior smoother statistics under loglinear: -Inf for auxiliary variables of lagged exogenous variables
- `occbin-check-ahead-periods` (JDyn-only): OccBin: simul_check_ahead_periods above simul_max_check_ahead_periods
- `occbin-irf-exo-pos` (JDyn-only): OccBin: occbin.irf with shocks(surprise) covering fewer shocks than the model has
- `occbin-write-regimes-rows` (JDyn-only): OccBin: occbin_write_regimes(periods=...) labels the rows with the periods but fills them with the first regimes
- `occbin-inversion-filter-rng` (JDyn-only): OccBin inversion filter: csolve's random search draws from the global random stream
- `backward-initial-guess-redraw` (JDyn-only): dynare_solve: the repair of a non-evaluable initial guess redraws the non-zero entries
- `backward-lagged-exogenous-history` (JDyn-only): backward models: history of the auxiliary variable of a lagged exogenous variable

pydyn ids with no counterpart in JDyn (no flag branch):  cycle-reduction-check, dseries-plot-xticks,
csminwel-analytic-gradient, ad-*, mh-posterior-draws-index, prior-irfs-auxiliary-variables, korder-varexo-det, particle-*.

## Suite

Full suite (`test/runtests.jl`): all passed, SUITE-RC 0.

## Not covered / notes

- Epilogue "leads of the vector case from t - lead" (`lead_sign` in `epilogue_dynamic`): unreachable, because a definition with a lead of another variable
  is skipped earlier (the series would run past the sample), so no id was registered; the dead `lead_sign` code is kept as before.
- Defects JDyn reproduces without any switch are not warned about (no branch to put the call in): `+occbin/forecast.m` size mismatch (src/results_parity2.jl),
  `pac.mce.parameters` undefined variable (src/pac.jl), the homotopy wrong terminal steady state (docs/STATUS.md "Open checks").
- `occbin-inversion-filter-rng` warns when the inversion filter picks its generator, not when csolve's random search is first used (the draw may never
  happen in a given run); the warning is therefore conservative.
- `mh-recover-function-evals` has no JDyn test that records both values; the evidence is the Dynare 7.2 source.
- Debatable: `forecast-hpd-bands-trend` (Jacob ruled it a bug in both ports), `filter-initial-state` (the stationary-case centring on T a is a bug by the
  smoother's own documentation, but the intent of Dynare's `filter_initial_state` for `a(0)` is not documented), `backward-initial-guess-redraw`
  (Dynare's comment and code disagree; the comment was taken as the intent).

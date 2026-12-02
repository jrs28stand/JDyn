# Refusals pass 1 progress (branch refusals1, from main 492f9ca)

Items of docs/REFUSALS.md in this order: #4, #6, #1, #8, #13.

## #4 pfwee_learnt_in (done)

- `endval(learnt_in=<date>)` for the first period was resolved without the date context (results.jl) and ran as a plain endval; Dynare keeps it as news (M_.learnt_endval), the information set of period 1. Fixed in results.jl and `_pf_replay`/pfwee solver (a `level` endval at period 1 sets terminal_info(:,1)).
- `get_simulation_periods.m` with dates (pf_functions.jl `_pfo_periods`): periods from options_.simul.first/last_simulation_period when options_.periods = 0, with the consistency check.
- The .mod's verbatim block resets `options_.simul.first_simulation_period = dates()`; the interpreter treated options_.simul as unknown after the setup statement. `_publish_simul_options!` (results.jl) puts options_.simul (dates as `dates` objects, Dynare's defaults for the fields JDyn knows) into the host's options_ so the assignment works. No change in src/matlab.
- Verdicts: pfwee_learnt_in_dseries and _bare_1st_period refused -> partial (same endo_simul/steady_state 5.6e-06 deviation as the integer-period twins pfwee_learnt_in / pfwee_learnt_in_bare_1st_period, which are partial on main).

## #6 initval_histval_series (done)

- New `_pf_histvalf_initvalf` (perfect_foresight.jl) is a port of histvalf_initvalf.m on dates: `series=` (a dseries of the MATLAB workspace),
  datafile, first_obs / last_obs / nobs / first_simulation_period / last_simulation_period as observation numbers or dates, the HISTVAL checks;
  `dynamic_set_auxiliary_series` rebuilt from the aux_vars of the JSON for the lead/lag types 0-3 (endogenous and exogenous chains).
- The statements run in place (results.jl `_hv_file_statement!`): `oo_.initval_series` (a dseries, readable by the file's MATLAB lines) and
  `options_.periods` as the driver sets them; `histval_file` sets `M_.endo_histval` / `M_.exo_histval` (n x maximum_lag). The perfect foresight
  replay takes the selection computed where the statement ran (cache per statement); a series the file has not created yet is skipped.
- `Simulated_time_series` follows construct_simulation_dseries.m with `oo_.initval_series` (first date, merge).
- Verdicts: `histval_initval_file/ramst_initval_file_with_dseries` refused -> match; `sim_exo_lead_lag_initvalf` refused -> match;
  `smoother2histval/fs2000_simul` refused -> wrong, cause proven: it loads M_.params and fs2000_histval.mat from JDyn's own `fs2000_smooth`
  run, whose posterior mode differs from Octave's (that file is `partial`: "evaluated at a different optimiser end point"). With Octave's
  M_.params and Octave's fs2000_histval.mat (test/ref_refusals1/fs2000_simul_params.mod) JDyn's endo_simul equals the reference to 2.7e-14
  (the same two NaN cells, rows 15-16 of period 1, in both).

## #1 preprocessor_inc_files (done)

- `pac.print` / `var_expectation.print` (pac.jl `_print_expectations!`, `_write_expectations`) are ports of print_expectations.m / write_expectations.m; they write
  `<fname>/model/pac-expectations/*.inc` and `<fname>/model/var-expectations/*.inc` (the messages "Parameters declarations ... saved in" included).
  The `.inc` files' content matches the Octave reference store's (apart from the date header).
- Fix found on the way (backward.jl `_backward_initial`): Dynare's checkdatabase.m always overwrites the auxiliary-variable rows of the initial path;
  JDyn kept NaN there, which made the pac `substitution` simulations NaN against finite reference values.
- Harness fix (test/acceptance/accept_worker.jl): the setup run of earlier files (example1 -> substitution) now uses the same rng kwargs as the file itself,
  otherwise the "Simulations do not match!" check of the var-expectations substitution files compared different shocks.
- Not done: the `evaluate.m` include of the pac folders is skipped (not needed by the 10 files).
- Verdicts (refused -> match): var-expectations/6, 6-with-time-shift, 7, 8 `substitution`; pac/var-5, var-6, var-7, var-8, var-9, trend-component-14 `substitution`.
  pac/var-5/example1 match. The NaN fix may change other backward-model files: checked in the folder sweep.

## #8 var_trend_models (done)

- pac.jl: `get_ar_ec_matrices` (reads the AR/EC matrices off the dynamic Jacobian at ones, with the aux-variable chasing of findLhsInAuxVar / findVarNoLag /
  findLagForVar; fills oo_.<type>.<name>.ar / ec / ar_idx / ec_idx) and `get_companion_matrix_legacy` (var and trend_component, outputs [A0, AR, B],
  CompanionMatrix, list_of_variables_in_companion_var), replacing the Unsupported stubs.
- `feval([M_.fname '.trend_component_ar_a0'], ...)`: pac.jl wraps the interpreter's `feval` builtin (no change in src/matlab): a dotted two-part name is
  dispatched to the model's package function (PKG_FUNCS `*.name`), other names go to the original feval.
- Verdicts: legacy/tcm1, vm1, vm2, vm3 and tcm6 refused/port-error -> match; legacy/tcm2-5 partial -> match.

## #13 pfwee_marginal_linearization (implemented, verdicts not reached; open)

- Implemented the two-simulation hand-over of perfect_foresight_with_expectation_errors_solver.m: the raw `sim1` / `sim2` (endo, exo, share) of an information
  period are kept (`out["sim1"]`, `out["sim2"]`), cut by `increment` columns and passed to the next period's `_pf_solve` (`PFSim.prev`); `_pf_prev_start` is
  the `marginal_linearization_previous_raw_sims` branch of perfect_foresight_solver.m (shareorig, endoorig, exoorig with the controlled-path override) for both
  the first simulation and the extra one. The "marginal linearization together with expectation errors is not implemented" refusal is removed (perfect_foresight.jl and pf_functions.jl).
- Result: all three files run to status true. Acceptance: `pfwee_homotopy_marginal_linearization` and `pfwee_homotopy_marglin_condpaths` are `wrong`
  (first columns agree to 4e-7 relative, the difference then grows by about 8% per period: the model is explosive, the endpoints are 1e6-1e7 in both stores, and with
  opposite signs, so the comparison is dominated by solver noise amplified 20 times by the marginal extrapolation; not proven to be only noise).
  `pfwee_marginal_linearization` fails its own check (max abs diff 1.96 against 1e-3): its hand simulations (perfect_foresight_solver called from the .mod at 80% and 79%)
  and JDyn's pfwee information-period-1 simulation at 80% differ by 5e-3 in consumption (3.0301 against 3.0247), although the two agree to 1e-8 at 100% of the shock
  (no homotopy). So the share < 1 scenario of the pfwee solver differs from the hand-made one by something not found; the cause is NOT established.
  Not proven wrong by a documented cause; left as open for the next pass. Suggested next step: compare `_pf_scenario` at share 0.8 with the .mod's hand setup term by term
  (initial condition, terminal steady state, exogenous path).

## Closing

- tcm6 now runs and `save`s `AR0`/`AR1` (3-D); the interpreter's `_to_mat` had no 3-D method, so `tcm6_data.mat` was not written and tcm7 (which loads it) went from match to refused in the folder sweep. Fixed from pac.jl (a `_to_mat` method for 3-D arrays, no change in src/matlab; the cleaner place is builtins_extra.jl: a note for whoever owns src/matlab). tcm7 match again; tcm8 stays port-error as in the baseline (loads a 62-parameter file into a 58-parameter model: the same message as before).
- Full suite: SUITE-RC 0 (test_refusals1: 15/15).
- Folder sweep (`/home/claude/accept_rf1_folders`, deterministic_simulations, pac, var-expectations, trend-component-and-var-models, var-model, histval_initval_file, smoother2histval): no lost match after the tcm7 fix. Gains beyond the 5 items: about 30 `pac/*/example1` files wrong -> match (the NaN overwrite of the auxiliary rows in the backward initial path), vm4 partial -> match.

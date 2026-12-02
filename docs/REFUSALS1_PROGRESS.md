# Refusals pass 1 progress (branch refusals1, from main 492f9ca)

Items of docs/REFUSALS.md in this order: #4, #6, #1, #8, #13.

## #4 pfwee_learnt_in (done)

- `endval(learnt_in=<date>)` for the first period was resolved without the date context (results.jl) and ran as a plain endval; Dynare keeps it as news (M_.learnt_endval), the information set of period 1. Fixed in results.jl and `_pf_replay`/pfwee solver (a `level` endval at period 1 sets terminal_info(:,1)).
- `get_simulation_periods.m` with dates (pf_functions.jl `_pfo_periods`): periods from options_.simul.first/last_simulation_period when options_.periods = 0, with the consistency check.
- The .mod's verbatim block resets `options_.simul.first_simulation_period = dates()`; the interpreter treated options_.simul as unknown after the setup statement. `_publish_simul_options!` (results.jl) puts options_.simul (dates as `dates` objects, Dynare's defaults for the fields JDyn knows) into the host's options_ so the assignment works. No change in src/matlab.
- Verdicts: pfwee_learnt_in_dseries and _bare_1st_period refused -> partial (same endo_simul/steady_state 5.6e-06 deviation as the integer-period twins pfwee_learnt_in / pfwee_learnt_in_bare_1st_period, which are partial on main).

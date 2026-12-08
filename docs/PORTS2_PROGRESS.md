# ports2 progress log

Branch `ports2` (from main c30b754).

## Coordinator addition (item 3): dynare_solve redraw rule  (DONE)
- src/steady.jl `_dynare_solve` now takes `bugs::Bool` and picks the redrawn entries with `_bwd_redraw_indices` (src/backward.jl): the 0
  entries plus non-finite ones (all if none), `dynare_bug("backward-initial-guess-redraw", bugs)` reproducing Dynare's `find(x)`.
  Callers: steady state / block solves (`_solve_static`), Ramsey steady state, the three backward-model solves. No redraw exists in the
  perfect-foresight code. `bugs` comes from `options_.replicate_dynare_bugs` (ws) or the model's `matlab_options` (`_model_replicate_bugs`;
  `dynare(file; replicate_dynare_bugs=true)` now also sets it there).
- Registry text says it reaches every dynare_solve call; README regenerated. Test: test/test_ports2.jl.

## Item 3: registry alignment with pydyn  (first pass)
Registered and branched (default corrected, replicate reproduces), README regenerated:
- `korder-varexo-det` (pydyn's id): order >= 3 / k_order_solver with varexo_det. Corrected by default (solved with varexo_det at steady state, as
  before); `replicate_dynare_bugs=true` stops with Dynare's out-of-bound error (`_check_korder_varexo_det`, stoch_simul and the driver's `dr` call).
- `occbin-forecast-exo-pos` (JDyn-only): the `+occbin/forecast.m` size mismatch. By default the forecast now uses all the model's shocks; replicate: the old error.
  test_parity2_occbin.jl updated (default runs, replicate errors).
- `pac-mce-parameters-equations` (JDyn-only): `pac.mce.parameters` optim_additive loop reads `equations.(eqtag)...`; corrected reads `pacmodel.optim_additive.scaling_factor(i)`
  (what the three sibling loops of the same file do); replicate: Dynare's error. No Octave number exists for the corrected branch (Dynare cannot run it): untested numerically.
- `homotopy-terminal-steady-state` (JDyn-only, `reproduced_only`): the terminal steady state accepted at `steady_tolf` (1e-6). No corrected behaviour can be defined
  (the right answer depends on a tolerance the user sets), so JDyn reproduces Dynare in both settings; the warning appears when the accepted residual exceeds 1e-8.
  The registry got a `reproduced_only` field (README switch line says "none").
Not applicable in JDyn (feature absent or refused; recorded here, no registry entry):
- `cycle-reduction-check`: dr=cycle_reduction is solved with QZ (agrees to 4e-15, docs in option_policy.jl); no cycle_reduction mex check exists.
- `dseries-plot-xticks`: `plot` of a dseries is skipped by JDyn's graphics layer (`_skipped("plot of a dseries")`).
- `csminwel-analytic-gradient`, `ad-presample-score`, `ad-initial-covariance`, `ad-measurement-error-score`, `ad-calibrated-shock-covariance`,
  `ad-univariate-correlation`: analytic_derivation is honoured with numerical derivatives (src/estimation.jl warns), csminwel is numerical only.
- `particle-iterate-law-of-motion`, `particle-auxiliary-pruning`: nonlinear filters are order 2 only (order >= 3 refused).
- `prior-irfs-auxiliary-variables`, `mh-posterior-draws-index`: wait for item 1 (`prior irfs`, posterior-draws writer).

## Item 2: pfwee marginal linearization  (DONE for pfwee_marginal_linearization; the other two are not reproducible)
Cause (found by comparing JDyn's workspace with an Octave run of the same file, `sim*_*` and `steady_state` of every hand simulation):
the share<1 scenario of the pfwee solver was NOT wrong. The file's own hand simulations were: after `perfect_foresight_with_expectation_errors_solver(
homotopy_max_completion_share = 0.8, homotopy_marginal_linearization_fallback, ...)` the interpreter marks `options_.simul` as unknown (`forget!`), and the
file's `options_.simul.homotopy_max_completion_share = 1; options_.simul.homotopy_marginal_linearization_fallback = 0;` raised Unsupported inside the
nested assignment (peek_field of an unknown field) and was dropped silently. The hand `perfect_foresight_solver` calls therefore kept the command's
0.8 / 0.01 and extrapolated linearly (terminal steady state 34.3387 instead of 34.4480, consumption 3.0247 instead of 3.0301, the 5e-3 of the earlier note).
Fix: src/matlab/interp.jl `_assign_chain`: a nested field assignment `options_.<struct>.<leaf> = v` on a struct the command left unknown creates the struct
with the leaf; `_apply_matlab_options!` merges it into the workspace's struct (leaf overwritten, the command's other fields kept).
Evidence: all six hand simulations now equal Octave's to 2.5e-5 (endpoint residual tolerance of the steady state, 1e-8 in the steady states);
the file's own check gives 5.3433e-4 (Octave 5.34496e-4); acceptance (accept_compare, single file): `pfwee_marginal_linearization` match (endo_simul within
the pf class tolerance, max abs 1.5e-5).
`pfwee_homotopy_marginal_linearization` / `_marglin_condpaths`: still wrong. The reference's own path is garbage in its tail (Octave warns "matrix singular to
machine precision" repeatedly; its consumption turns negative, capital 9.5e7 at period 199 against JDyn's smooth 1.1e7; its terminal steady state is
-1.9e6 / -4.5e7, not a steady state of the model). The two paths agree to 1e-6 relative in the first 10 periods and diverge from there: noise amplified by
the explosive model. JDyn's terminal state (1.2449e6, 1.108e7) is the true steady state at x = 1. No fix possible without reproducing Octave's rounding.
Test: test/test_ports2.jl (the file's own check, test/data/pfwee_marginal_linearization.mod). Other affected statements: any `.mod` that assigns
`options_.<struct>.<leaf>` after a command given options of that struct (e.g. `options_.simul.*`, `options_.optim_opt.*`) was silently dropped before.

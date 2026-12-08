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

# ports2 progress log

Branch `ports2` (from main c30b754).

## Coordinator addition (item 3): dynare_solve redraw rule  (DONE)
- src/steady.jl `_dynare_solve` now takes `bugs::Bool` and picks the redrawn entries with `_bwd_redraw_indices` (src/backward.jl): the 0
  entries plus non-finite ones (all if none), `dynare_bug("backward-initial-guess-redraw", bugs)` reproducing Dynare's `find(x)`.
  Callers: steady state / block solves (`_solve_static`), Ramsey steady state, the three backward-model solves. No redraw exists in the
  perfect-foresight code. `bugs` comes from `options_.replicate_dynare_bugs` (ws) or the model's `matlab_options` (`_model_replicate_bugs`;
  `dynare(file; replicate_dynare_bugs=true)` now also sets it there).
- Registry text says it reaches every dynare_solve call; README regenerated. Test: test/test_ports2.jl.

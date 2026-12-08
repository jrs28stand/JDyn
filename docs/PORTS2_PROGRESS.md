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

## Item 1a: posterior draws writer  (DONE)

`src/posterior_draws.jl`: `<fname>/metropolis/<fname>_posterior_draws<k>.mat` as `select_posterior_draws` writes it (`pdraws`: row per draw, the
parameters and, when the decision rules of all the draws fit in `options_.MaximumNumberOfMegaBytes`, the decision rule of each draw; `estim_params_`),
the pieces of `estim_params_` that Dynare's own code reads, and `set_parameters_locally` (callable from a .mod file). The `moments_varendo` branch of
the posterior stage writes the files before the moments (as Dynare). Evidence: `test/test_ports2.jl` (mhf.mod; 71 checks against the files of an Octave 8.4
run: pdraws, `estim_params_`, `chk.mat` of the file's own checks, the multi-file layout). Registered: `mh-posterior-draws-index` (pydyn's id).
Limit: the two infinite eigenvalues of the decision rule are not reproducible (Octave 1.4e15 / 1.9e16, here +-5e7); the tests compare the finite ones.

## `method_of_moments`  (refusal)

`method_of_moments` ran silently as a no-op (oo_.mom empty). It now throws `Unsupported`. Evidence: `test/test_ports2.jl`.

## Generic interpreter fix found with item 2

`options_.<struct>.<leaf> = v` in a .mod file after a command that created `<struct>` in `options_` (pfwee's `options_.simul.*`): the assignment now
reaches the stored struct (`src/matlab/interp.jl`, `_assign_chain`: a name the host options do not know is not read before a leaf assignment).

## Item 1b: the `prior` command  (DONE; validated against Octave with replayed randg/rande)

`src/prior_command.jl` (port of pydyn's results_prior.py, checked against Dynare 7.2's cli/prior.m, prior_sampler.m, @dprior/draw.m,
print_table_prior.m, optimize_prior.m, print_moments_implied_prior.m, prior_analysis.m):

- `prior plot | table | moments | simulate | optimize | moments(distribution) | irfs(distribution)` (command syntax and `prior('table')`); the parser knows
  `prior` as a command word; the words run in prior.m's order. `prior` runs `dynare_estimation_init`'s side effects (`oo_.prior`, `oo_.dr` state-space
  fields, `options_.varlist`, `number_of_observed_variables`) and writes `<fname>/prior/definition.mat` as set_prior.m does.
- `prior_sampler`: `prior_draw_dynare` is `@dprior/draw.m` (uniform and normal from Octave's `rand`/`randn` stream with `random=:octave`; gamma, beta,
  inverse gamma and Weibull through `gamrnd`/`betarnd`/`wblrnd` of src/replay.jl: a recording of Octave's `randg`/`rande` replays an Octave run exactly,
  without one a Julia generator gives a sample of the prior). `<fname>/prior/draws/prior_draws<k>.mat` (`pdraws`, `estim_params_`, decision rules
  when `drsave`), shares and prior mass printed as Dynare does, BK / steady-state failure codes (`_prior_solve_info`).
- `moments(distribution)` / `irfs(distribution)` write `<fname>_endogenous_variables_prior_draws.mat` and print the implied-prior tables.
- `prior optimize`: `optimize_prior.m` (random initial guess from Dynare's `randn`, then newrat or csminwel on the minus logged prior density).
- `compute_moments_varendo('prior', ...)` (`oo_.PriorTheoreticalMoments.dsge`): the draws are made or reused as `check_prior_analysis_data` decides.

Evidence (`test/test_ports2.jl`, data in `test/data/prior`): prior_t (300 draws), prior_t2 (every shape, irfs, PriorTheoreticalMoments, 120 draws) and
prior_t3 (`prior optimize`: initial guess identical, optimum to 2e-4) from pydyn's Octave pack; pfail.mod (200 draws, 43 % BK indeterminacy; Octave run made
here: shares, info codes, NaN columns, the "Cannot solve the model on the prior mode" message) and paux.mod (auxiliary variable).
Agreement: draws, definition.mat and decision rules to 1e-13..1e-9, moments of the draws to 1e-8 (with the same random numbers).

New Dynare defects found by Octave runs here (registered, corrected by default, reproduced with `replicate_dynare_bugs=true`):
`prior-irfs-auxiliary-variables` (pydyn's id; `=: nonconformant arguments (op1 is 4x8, op2 is 5x8)`), `prior-moments-failed-draws`
(`compute_moments_varendo('prior')` stops at the first prior draw that does not solve: `scalar` / `matrix cannot be indexed with .`),
`prior-moments-no-saved-dr` (it stops whatever the draws when the decision rules did not fit in `MaximumNumberOfMegaBytes`: `matrix cannot be
indexed with {`; with default `prior_mc = 20000` this is every model of some size), `prior-order-not-restored` (`prior moments` returns early without
restoring `options_.order`). Not registered: `count_static_undefined` (prior_sampler.m counts INFO = 1 with a variable that is never initialised; JDyn
never produces INFO = 1).

Not done in this item: `prior plot` figures are emitted through the estimation figure code (`prior_figures`), not compared with Octave's;
`compute_moments_varendo('posterior', ...)` called by hand from a .mod file is refused (the estimation command computes the posterior moments).

## Acceptance outcomes (ports2)

- gsa/ls2003a: match.
- gsa/ls2003prior: match (compared with accept_compare, scope accept_scope_jdyn.json).
- moments/fs2000_post_moments: still refused. After the `restore!` relaxation (M_ views H, Correlation_matrix, Correlation_matrix_ME are accepted when they equal the host's current views, so `M_=set_parameters_locally(M_,...)` loops interpret), the remaining blocker is the function-form `[info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, var_list_)`. It is not implemented; no other corpus file needs it.

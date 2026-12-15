# Discretion round (15 Dec 2026): estimation under `discretionary_policy`

Branch `discretion` (from local main 2fdc4f4). Task: port Dynare 7.2's estimation with discretionary policy, as pydyn did.
Dev runner /tmp/jr-discr; acceptance tag `discr`, out dir /home/claude/accept_discr. Octave shadow runs: /tmp/discr_oct (full
dennis_1_estim.mod, 6229 calls of discretionary_policy_1) and /tmp/discr_oct_short (mh_replic = 200, 802 calls), each with a copy of
discretionary_policy_1.m logging `info | M_.params | H(:) | G(:)` per call (`DISCR_LOG.m`); JDyn writes the same format when
`JDYN_DP_LOG=<file>` is set. Comparator: /home/claude/work/discr-tools/cmp_calls.py (octave log, jdyn log).

## Plan / design (from pydyn's 9 Dec notes and Dynare's sources)
- compute_decision_rules.m calls discretionary_policy_1 (not resol) when options_.discretionary_policy: `first_order` dispatches to
  `discretionary_policy` for such models (src/perturbation.jl `_first_order_discretion`).
- Persistent Hold (m.cache[:dp_Hold]): moved only by solves Dynare makes. No solve cache under discretion (est.solve), the sites
  that only want a steady state pass `store_hold=false`, evaluate_planner_objective's own solve does not store.
- Posterior moments read the rules select_posterior_draws stored per draw (ws.state[:draw_rules]), in draw order; the posterior
  smoother and forecast solve twice per draw (`_presolve_draw`).

## Log
### 15 Dec, 06:30-07:00: port and call-by-call verification
Divergences found one by one against the Octave call log (each fixed; all calls then bit-identical):
1. JDyn had no solve for discretionary models in estimation (`first_order` solved the first-order model): `first_order` now
   dispatches to `discretionary_policy` (compute_decision_rules.m); a failure is a BlanchardKahnError (penalty 0.1 as Dynare's info 6x).
2. `est.solve_cache` returned cached solutions: off under discretion (every evaluation solves).
3. Extra solves Dynare does not make, each moving Hold: steady-state-only `first_order` calls (results_estimation, `store_hold=false`);
   posterior_mode's re-evaluation at the initial point (initial_estimation_checks' result is reused); the objective at the mode
   (`ModeResult` log density taken from the evaluation the optimiser made, `_remember_evaluation!`); evaluate_planner_objective's own solve.
4. `apply_estimates!` emptied `m.cache` and with it Hold.
5. First divergence of H at call 0 (5.5e-17): the engine used Julia's BLAS/LAPACK; under Octave mode the loop of
   discretionary_policy_engine.m now uses omtimes/oinv/omldivide/onorm1 in the m-file's association order (as pydyn).
6. Posterior moments read the stored rules (ws.state[:draw_rules], draw order); the posterior smoother and forecast pre-solve per draw.
7. Identification (`identification;` in the file): analytic_derivation_mode reset to -1 as run.m; fjaco evaluates at x before and after
   the loop; the 'dynamic_model' fjaco block and analysis.m's stoch_simul and dsge_likelihood solves are made (Hold only).
Evidence (shadow discretionary_policy_1.m logging `info | params | H | G`, JDyn `JDYN_DP_LOG`, /home/claude/work/discr-tools/cmp_calls.py):
- short file (mh_replic 200: mode, hessian, MH, smoother, bayesian_irf, moments_varendo): 802/802 calls, params, info, H and G bit-identical;
- same + `identification;`: 829/829; full dennis_1_estim (2000 draws): the 6203 estimation calls bit-identical (identification part
  checked on the short file; the full-file identification run showed 12 vs 27 calls before item 7).
- test/test_discretion.jl (data/discretion/octave_calls.txt = Octave's 802 calls).
Acceptance discretionary_policy/dennis_1_estim: before = refused (log posterior not finite); after = `accepted` (known-differences entry
already in pydyn's accept_known.json, Jacob 9 Dec): 5 kernel-density rows differ (Smoother.Init_State.density.{y,i,pi,q},
SmoothedVariables.density.pi_c); pydyn had 10. Not traced in JDyn to the bandwidth count; same cause as pydyn's trace.
